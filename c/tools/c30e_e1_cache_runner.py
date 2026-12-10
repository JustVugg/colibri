#!/usr/bin/env python3
"""Cache-specific R2/R3a harness (separately reviewed profile; preparation
state: no target arm is authorized by its existence).

Ten arms, five per backend in fixed order:
  cold_off (accounting-OFF control), cold_on #1, cold_on #2 (each fresh
  empty cache dir), warm_on #1, warm_on #2 (both restore the cold_on #1
  cache object). Each arm is one teacher-forced diagnostic process:
  64-token seed prefill, then ordinary single-token steps to ends 65/66,
  with complete captures pre-store / post-restore / end65 / end66.

Ordinary supervision (c30e_e1_supervised_runner) is imported unchanged
for campaign ledger/lock, frozen target gate, stale-process proof and
identity digests; this runner binds the separate diagnostic binaries
and its own exact environment allowlist. Execution (`run`) requires an
explicit separate --target-authorized decision; `prepare`, `validate`
and `finalize` never launch an engine.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import c30e_e1_cache_accounting as accounting
import c30e_e1_cache_compare as cache_compare
import c30e_e1_qual_capture as qual
from c30e_e1_memory import run_monitored
from c30e_e1_supervised_runner import (campaign_decision, campaign_files,
                                       campaign_lock, host, outside,
                                       resolve_campaign_policy, save,
                                       sha256, snapshot_digest, stale_processes,
                                       sync_directory, target_runtime, valid_id)

SHAPE_BASE = {"layers": 40, "logit_rows": 1, "topk": 8, "kv_heads": 2,
              "head_dim": 256, "kv_bytes": 2, "rec_cells": 524288,
              "conv_cells": 24576, "vocab": 248320, "experts": 256,
              "attention_layers": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
              "routed_layers": list(range(40))}
ORDER = ["cold_off", "cold_on", "cold_on", "warm_on", "warm_on"]
KIND_SUFFIX = ["cold-off", "cold-on-1", "cold-on-2", "warm-on-1", "warm-on-2"]


def capture_spec(checkpoint, end, rows, route_rows):
    spec = dict(SHAPE_BASE)
    spec.update({"end": end, "rows": rows, "route_rows": route_rows})
    return spec


def capture_specs():
    return {
        "pre": capture_spec("pre", 64, 64, 64),
        "post": capture_spec("post", 64, 64, 0),
        "end65": capture_spec("end65", 65, 1, 1),
        "end66": capture_spec("end66", 66, 1, 1),
    }


def run_id_for(arm, idx):
    return f"r2r3a-{arm}-{KIND_SUFFIX[idx]}"


def expected_sequence():
    seq = []
    order = 0
    for arm in ("cpu", "metal"):
        for idx, kind in enumerate(ORDER):
            seq.append({"order": order, "arm": arm, "kind": kind,
                        "run_id": run_id_for(arm, idx)})
            order += 1
    return seq


def expected_env(*, arm, kind, snapshot, cache_dir, captures):
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/nonexistent",
           "SNAP": str(snapshot), "OMP_NUM_THREADS": "1", "Q36_KV": "f16",
           "COLI_LOOKUP": "0", "Q36_MTP": "0", "Q36_EXP_I8": "0",
           "COLI_METAL_IQ2_FUSE_GU": "0", "Q36_E1_ACCOUNTING": "1",
           "Q36_IQ2_VERBOSE": "1", "COLI_METAL_RESSET": "0",
           "COLI_METAL_UNTRACKED": "0",
           "COLI_PROMPT_CACHE": "1", "COLI_PROMPT_CACHE_MIN": "64",
           "COLI_PROMPT_CACHE_DIR": str(cache_dir),
           "COLI_PROMPT_CACHE_MAX": "0", "COLI_PROMPT_CACHE_GB": "0",
           "Q36_EXEC_PROFILE": "0" if kind == "cold_off" else "1",
           "C30E_CACHE_QUAL": kind,
           "C30E_CACHE_QUAL_PRE": str(captures["pre"]),
           "C30E_CACHE_QUAL_POST": str(captures["post"]),
           "C30E_CACHE_QUAL_END65": str(captures["end65"]),
           "C30E_CACHE_QUAL_END66": str(captures["end66"]),
           "C30E_MEMORY_PHASES": "1"}
    if arm == "metal":
        env.update({"COLI_METAL_IQ2_XXS": "1", "COLI_METAL_IQ2_ZC_REG": "1",
                    "Q36_GQ_ZC": "1", "COLI_METAL_IQ2_XXS_BATCH": "1"})
    else:
        env.update({"COLI_METAL_IQ2_XXS": "0", "COLI_METAL_IQ2_ZC_REG": "0",
                    "Q36_GQ_ZC": "0", "COLI_METAL_IQ2_XXS_BATCH": "0"})
    return env


def dependencies(arm, idx):
    ids = [run_id_for(arm, i) for i in range(idx)]
    kind = ORDER[idx]
    if kind == "warm_on":
        return [run_id_for(arm, 1), run_id_for(arm, 2)]
    return ids[-1:] if ids else []


def build_spec(*, evidence_root, arm, idx, binary, snapshot, prefix_path):
    evidence_root = Path(evidence_root)
    kind = ORDER[idx]
    rid = run_id_for(arm, idx)
    campaign = evidence_root / "campaign"
    captures = {k: evidence_root / "arms" / rid / "captures" / f"{k}.bin"
                for k in ("pre", "post", "end65", "end66")}
    if kind == "warm_on":
        cache_dir = evidence_root / "cache" / run_id_for(arm, 1)
        cache_source = run_id_for(arm, 1)
    else:
        cache_dir = evidence_root / "cache" / rid
        cache_source = rid
    prefix = json.loads(Path(prefix_path).read_text())
    seq = {s["run_id"]: s for s in expected_sequence()}
    return {
        "run_id": rid, "campaign_id": "r2r3a-20261210",
        "campaign_dir": str(campaign), "order": seq[rid]["order"],
        "arm": arm, "kind": kind, "requires_all": dependencies(arm, idx),
        "binary": str(binary), "binary_sha256": sha256(binary),
        "binary_kind": "cache-diagnostic-metal" if arm == "metal" else "cache-diagnostic-cpu",
        "build_features": {"metal": arm == "metal", "qpack": arm == "metal",
                           "cuda": False, "vulkan": False,
                           "c30e_first_divergence": True, "c30e_cache_qual": True},
        "snapshot": str(snapshot), "snapshot_sha256": snapshot_digest(snapshot),
        "prefix": {"path": str(prefix_path), "sha256": sha256(prefix_path),
                   "prompt_positions": len(prefix["prompt_ids"]),
                   "positions": len(prefix["full_ids"])},
        "argv": [str(binary), "16", "4", str(prefix_path)],
        "cache": {"dir": str(cache_dir), "source_run_id": cache_source},
        "captures": {k: str(v) for k, v in captures.items()},
        "capture_specs": capture_specs(),
        "env": expected_env(arm=arm, kind=kind, snapshot=snapshot,
                            cache_dir=cache_dir, captures=captures),
        "seed": {"prompt_positions": 64, "continuation_positions": [64, 65],
                 "ends": [65, 66]},
        "ordinary_profile": {"lookup": "0", "mtp": "0", "speculation": "off"},
    }


def validate_spec(spec):
    """Pure validation; opens only bound identity files. Fixed errors."""
    errors = []
    seq = {s["run_id"]: s for s in expected_sequence()}
    rid = spec.get("run_id")
    if not valid_id(rid) or rid not in seq:
        return None, ["unknown run_id"]
    arm, kind, order = seq[rid]["arm"], seq[rid]["kind"], seq[rid]["order"]
    if spec.get("arm") != arm or spec.get("kind") != kind or spec.get("order") != order:
        errors.append("arm/kind/order mismatch")
    idx = KIND_SUFFIX.index("-".join(rid.split("-")[2:]))
    if spec.get("requires_all") != dependencies(arm, idx):
        errors.append("dependency mismatch")
    binary = Path(spec.get("binary", ""))
    if not outside(binary) or not binary.is_file() or sha256(binary) != spec.get("binary_sha256"):
        errors.append("binary identity mismatch")
    feats = spec.get("build_features") or {}
    if feats.get("metal") is not (arm == "metal") or feats.get("qpack") is not (arm == "metal") \
            or feats.get("c30e_first_divergence") is not True \
            or feats.get("c30e_cache_qual") is not True \
            or feats.get("cuda") is not False or feats.get("vulkan") is not False:
        errors.append("build features mismatch")
    snap = Path(spec.get("snapshot", ""))
    if not outside(snap) or not snap.is_dir() or snapshot_digest(snap) != spec.get("snapshot_sha256"):
        errors.append("snapshot identity mismatch")
    prefix = Path((spec.get("prefix") or {}).get("path", ""))
    if not outside(prefix) or not prefix.is_file() \
            or sha256(prefix) != (spec.get("prefix") or {}).get("sha256"):
        errors.append("prefix identity mismatch")
    else:
        try:
            data = json.loads(prefix.read_text())
            prompt, full = data["prompt_ids"], data["full_ids"]
            if not (len(prompt) == 64 and len(full) == 66 and full[:64] == prompt):
                errors.append("prefix shape mismatch")
        except (ValueError, KeyError, TypeError):
            errors.append("prefix unreadable")
    captures = spec.get("captures") or {}
    specs = spec.get("capture_specs") or {}
    exp_captures = {k: str(Path(spec.get("campaign_dir", "")).parent / "arms" / rid / "captures" / f"{k}.bin")
                    for k in ("pre", "post", "end65", "end66")}
    if captures != exp_captures:
        errors.append("capture paths mismatch")
    for key in ("pre", "post", "end65", "end66"):
        p = Path(captures.get(key, ""))
        if not p.is_absolute() or os.path.lexists(p):
            errors.append("capture path not fresh")
            break
    if specs != capture_specs():
        errors.append("capture specs mismatch")
    else:
        for key, shape in specs.items():
            try:
                qual.shape(shape)
            except (ValueError, KeyError, TypeError):
                errors.append("capture shape invalid")
                break
    cache_dir = Path((spec.get("cache") or {}).get("dir", ""))
    root = Path(spec.get("campaign_dir", "")).parent
    exp_cache = root / "cache" / (run_id_for(arm, 1) if kind == "warm_on" else rid)
    if str(cache_dir) != str(exp_cache):
        errors.append("cache dir mismatch")
    env = expected_env(arm=arm, kind=kind, snapshot=snap, cache_dir=cache_dir,
                       captures={k: Path(v) for k, v in captures.items()})
    if spec.get("env") != env:
        errors.append("environment mismatch")
    if spec.get("argv") != [str(binary), "16", "4", str(prefix)]:
        errors.append("argv mismatch")
    if spec.get("seed") != {"prompt_positions": 64, "continuation_positions": [64, 65],
                            "ends": [65, 66]}:
        errors.append("seed mismatch")
    core = {"spec": spec, "arm": arm, "kind": kind, "run_id": rid}
    return (None if errors else core), errors


def prepare(args):
    root = args.evidence_root.resolve()
    if root.is_relative_to(REPO):
        args.parser.error("--evidence-root must be outside the checkout")
    if os.path.lexists(root):
        args.parser.error("--evidence-root must be fresh")
    src = json.loads(args.prefix193.read_text())
    if len(src.get("prompt_ids", [])) != 64 or len(src.get("full_ids", [])) < 66 \
            or src["full_ids"][:64] != src["prompt_ids"]:
        args.parser.error("prefix193 shape unexpected")
    prefix66 = {"prompt_ids": src["prompt_ids"], "full_ids": src["full_ids"][:66]}
    root.mkdir(parents=True)
    (root / "campaign").mkdir(mode=0o700)
    (root / "cache").mkdir()
    (root / "specs").mkdir()
    (root / "arms").mkdir()
    (root / "prefix66.json").write_text(json.dumps(prefix66, indent=2) + "\n")
    binaries = {"cpu": args.binary_cpu.resolve(), "metal": args.binary_metal.resolve()}
    specs = []
    for arm in ("cpu", "metal"):
        for idx in range(5):
            cid = run_id_for(arm, idx)
            if ORDER[idx] != "warm_on":
                (root / "cache" / cid).mkdir(parents=True)
            spec = build_spec(evidence_root=root, arm=arm, idx=idx,
                              binary=binaries[arm], snapshot=args.snapshot.resolve(),
                              prefix_path=root / "prefix66.json")
            path = root / "specs" / f"{cid}.json"
            path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
            specs.append({"run_id": cid, "spec": str(path),
                          "spec_sha256": sha256(path),
                          "env_sha256": hashlib.sha256(json.dumps(
                              spec["env"], sort_keys=True).encode()).hexdigest()})
    readiness = {"evidence_root": str(root), "campaign_id": "r2r3a-20261210",
                 "prefix66_sha256": sha256(root / "prefix66.json"),
                 "prefix193_sha256": sha256(args.prefix193),
                 "snapshot": str(args.snapshot.resolve()),
                 "snapshot_sha256": specs[0] and json.loads(
                     (root / "specs" / "r2r3a-cpu-cold-off.json").read_text())["snapshot_sha256"],
                 "binaries": {a: {"path": str(p), "sha256": sha256(p)}
                              for a, p in binaries.items()},
                 "arms": specs, "order": expected_sequence(),
                 "capture_expected_bytes": {
                     k: qual.expected_size(v)[1] for k, v in capture_specs().items()},
                 "engine_started": False}
    (root / "readiness.json").write_text(json.dumps(readiness, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"prepared": len(specs), "evidence_root": str(root),
                      "readiness_sha256": sha256(root / "readiness.json")}, sort_keys=True))
    return 0


def cache_inventory(cache_dir):
    files = sorted(p for p in Path(cache_dir).iterdir() if p.is_file()) \
        if Path(cache_dir).is_dir() else []
    return [{"name": p.name, "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in files]


def run_arm(spec, core, outdir, campaign, ledger_path, gate, ledger):
    arm_record = {"run_id": core["run_id"], "evidence_dir": str(outdir),
                  "status": "started"}
    ledger["arms"].append(arm_record)
    save(ledger_path, ledger)
    problems = []
    outdir.mkdir(parents=True, exist_ok=False)
    capdir = outdir / "captures"
    capdir.mkdir()
    kind = core["kind"]
    result = {"run_id": core["run_id"], "arm": core["arm"], "kind": kind,
              "spec_sha256": sha256(Path(spec["spec_path"])) if "spec_path" in spec else None,
              "mode": "cache-target", "gate": gate["name"],
              "engine_started": False}
    try:
        for key, shape in spec["capture_specs"].items():
            qual.preflight(Path(spec["captures"][key]), shape)
        cache_dir = Path(spec["cache"]["dir"])
        before_cache = cache_inventory(cache_dir) if kind == "warm_on" else []
        if kind == "warm_on" and len(before_cache) != 1:
            problems.append("warm cache source not exactly one object")
        if kind != "warm_on" and cache_dir.exists() and any(cache_dir.iterdir()):
            problems.append("cold cache dir not empty")
        stale_before = stale_processes()
        if stale_before:
            problems.append("stale process before launch")
        identity_before = {"binary": sha256(spec["binary"]),
                           "snapshot": snapshot_digest(spec["snapshot"]),
                           "prefix": sha256(spec["prefix"]["path"])}
        result["identity_before"] = identity_before
        result["cache_before"] = before_cache
        log, obs = outdir / "arm.log", outdir / "memory.jsonl"
        result["engine_started"] = True
        mon = run_monitored(spec["argv"], env=spec["env"], log=log, observations=obs,
                            arm=f"r2r3a-{core['run_id']}", timeout=gate["timeout"],
                            interval=0.5, swap_growth=gate.get("swap_growth"),
                            swap_limit=gate.get("swap_limit"),
                            admission_swap=gate["admission_swap"], policy=gate)
        result["monitor"] = mon
        if mon["exit"] != 0 or mon["stop"]:
            problems.append("monitor failure")
        if mon["cleanup"].get("live_children_after_signals") or mon["cleanup"].get("signals"):
            problems.append("cleanup not verified")
        # Captures per kind.
        expected_caps = ("post", "end65", "end66") if kind == "warm_on" \
            else ("pre", "end65", "end66")
        absent_caps = ("pre",) if kind == "warm_on" else ("post",)
        result["captures"] = {}
        for key in expected_caps:
            p = Path(spec["captures"][key])
            if not p.is_file():
                problems.append(f"capture missing {key}")
            else:
                result["captures"][key] = qual.validate(p, spec["capture_specs"][key])
        for key in absent_caps:
            if Path(spec["captures"][key]).exists():
                problems.append(f"unexpected capture {key}")
        # Cache object afterwards.
        after_cache = cache_inventory(cache_dir)
        result["cache_after"] = after_cache
        if kind == "warm_on":
            if [(c["name"], c["sha256"]) for c in after_cache] != \
                    [(c["name"], c["sha256"]) for c in before_cache]:
                problems.append("cache object changed across warm reader")
        elif len(after_cache) != 1:
            problems.append("cold cache object count != 1")
        # Accounting reconciliation from the owned log.
        text = log.read_text(errors="replace") if log.exists() else ""
        instrumented, regions = accounting.parse_exec(text)
        acct = accounting.reconcile(kind, instrumented, regions,
                                     accounting.parse_events(text),
                                     iq2_present="[qwen36 c30e-e1-iq2]" in text)
        result["accounting"] = acct
        if not acct["pass"]:
            problems.append("accounting reconciliation failed")
        # Identity must not change during the arm.
        if sha256(spec["binary"]) != identity_before["binary"] or \
                snapshot_digest(spec["snapshot"]) != identity_before["snapshot"]:
            problems.append("identity changed during arm")
        if stale_processes():
            problems.append("stale process after arm")
    except BaseException as exc:
        result["error"] = type(exc).__name__
        problems.append("arm exception")
    result["problems"] = problems
    result["valid"] = not problems
    verdict = outdir / "verdict.json"
    save(verdict, result)
    save(outdir / "manifest.json", result)
    arm_record["verdict_sha256"] = sha256(verdict)
    if problems:
        ledger["aborted"] = True
        ledger["abort_reason"] = problems
        ledger["failed_arm"] = core["run_id"]
        arm_record["status"] = "invalid"
        save(ledger_path, ledger)
        print("ARM INVALID " + json.dumps({"run_id": core["run_id"],
              "problems": problems}, sort_keys=True), file=sys.stderr)
        return 1
    arm_record["status"] = "valid"
    save(ledger_path, ledger)
    print("ARM VALID " + json.dumps({"run_id": core["run_id"]}, sort_keys=True))
    return 0


def run_target(args):
    if not args.target_authorized:
        args.parser.error("target execution requires a separate --target-authorized decision")
    spec = json.loads(args.spec.read_text())
    core, errors = validate_spec(spec)
    if errors:
        print("SPEC INVALID: " + "; ".join(errors), file=sys.stderr)
        return 2
    campaign = Path(spec["campaign_dir"]).resolve()
    if str(campaign) != str(args.campaign.resolve()):
        args.parser.error("--campaign must match the canonical directory bound in the spec")
    runtime = target_runtime()
    outdir = (Path(spec["campaign_dir"]).parent / "arms" / core["run_id"]).resolve()
    if os.path.lexists(outdir) and any(outdir.iterdir()):
        print("ARM REFUSED: evidence directory not fresh", file=sys.stderr)
        return 2
    campaign.mkdir(mode=0o700, exist_ok=True)
    ledger_path, lock_path = campaign_files(campaign)
    identity = {"campaign_id": spec["campaign_id"], "mode": "cache-target",
                "directory": str(campaign)}
    with campaign_lock(lock_path, core["run_id"]):
        if os.path.lexists(ledger_path):
            ledger = json.loads(ledger_path.read_text())
        else:
            ledger = {**identity, "aborted": False, "abort_reason": None,
                      "arms": [], "resource_policy": None}
        problem = campaign_decision(
            ledger, identity, core["run_id"], outdir,
            dependency={"requires_all": spec["requires_all"]} if spec["requires_all"] else None)
        if problem:
            print(f"CAMPAIGN REFUSED: {problem}", file=sys.stderr)
            return 2

        def persist():
            save(ledger_path, ledger)

        import c30e_e1_resource_policy as resource_policy
        with resource_policy.pressure_observation() as observation:
            gate, _sel = resolve_campaign_policy(ledger, "target", host, observation, persist)
        if gate is None:
            print("CAMPAIGN REFUSED: no target gate", file=sys.stderr)
            return 2
        spec = dict(spec)
        spec["spec_path"] = str(args.spec.resolve())
        return run_arm(spec, core, outdir, campaign, ledger_path, gate, ledger)


def load_arm(root, run_id):
    manifest = json.loads((root / "arms" / run_id / "manifest.json").read_text())
    spec = json.loads((root / "specs" / f"{run_id}.json").read_text())
    return spec, manifest


def finalize(args):
    root = args.evidence_root.resolve()
    results = {}
    ok = True

    def cmp_pair(label, a_run, a_key, b_run, b_key, routes):
        nonlocal ok
        sa, ma = load_arm(root, a_run)
        sb, mb = load_arm(root, b_run)
        path_a = root / "arms" / a_run / "captures" / f"{a_key}.bin"
        path_b = root / "arms" / b_run / "captures" / f"{b_key}.bin"
        rep = cache_compare.compare_captures(
            path_a, sa["capture_specs"][a_key], path_b, sb["capture_specs"][b_key],
            routes=routes, label=label)
        results[label] = cache_compare.safe_summary(rep)
        ok = ok and rep["equal"]

    for arm in ("cpu", "metal"):
        off, on1, on2, w1, w2 = (run_id_for(arm, i) for i in range(5))
        for key in ("pre", "end65", "end66"):
            cmp_pair(f"{arm}-off-vs-on1-{key}", off, key, on1, key, "exact")
            cmp_pair(f"{arm}-on1-vs-on2-{key}", on1, key, on2, key, "exact")
            if key == "pre":
                cmp_pair(f"{arm}-on1pre-vs-w1post", on1, "pre", w1, "post",
                         "prefix_absent_ok")
                cmp_pair(f"{arm}-on1pre-vs-w2post", on1, "pre", w2, "post",
                         "prefix_absent_ok")
                cmp_pair(f"{arm}-w1post-vs-w2post", w1, "post", w2, "post", "exact")
            else:
                cmp_pair(f"{arm}-on1-vs-w1-{key}", on1, key, w1, key, "exact")
                cmp_pair(f"{arm}-on1-vs-w2-{key}", on1, key, w2, key, "exact")
                cmp_pair(f"{arm}-w1-vs-w2-{key}", w1, key, w2, key, "exact")
        # Cache objects: cold1 == cold2, and cold1 unchanged by warm readers
        # (arm manifests already assert per-reader immutability).
        inv = {}
        for rid in (on1, on2):
            _, man = load_arm(root, rid)
            inv[rid] = [(c["name"], c["sha256"], c["bytes"]) for c in man["cache_after"]]
        same = inv[on1] == inv[on2]
        results[f"{arm}-cache-objects-cold1-cold2"] = {"equal": same}
        ok = ok and same
    report = {"equal": ok, "comparisons": results,
              "assertions": accounting.assertion_enumeration(),
              "assertions_enumerated": len(accounting.assertion_enumeration())}
    out = root / "campaign-comparison.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"equal": ok, "comparisons": len(results),
                      "report_sha256": sha256(out)}, sort_keys=True))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--evidence-root", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--binary-cpu", type=Path, required=True)
    p.add_argument("--binary-metal", type=Path, required=True)
    p.add_argument("--prefix193", type=Path, required=True)
    p.set_defaults(parser=ap, func=prepare)
    p = sub.add_parser("validate")
    p.add_argument("--spec", type=Path, required=True)
    p.set_defaults(parser=ap, func=lambda a: _validate(a))
    p = sub.add_parser("run")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--target-authorized", action="store_true")
    p.set_defaults(parser=ap, func=run_target)
    p = sub.add_parser("finalize")
    p.add_argument("--evidence-root", type=Path, required=True)
    p.set_defaults(parser=ap, func=finalize)
    args = ap.parse_args()
    return args.func(args)


def _validate(args):
    spec = json.loads(args.spec.read_text())
    core, errors = validate_spec(spec)
    print(json.dumps({"valid": not errors, "errors": errors,
                      "run_id": spec.get("run_id")}, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
