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
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import c30e_e1_cache_accounting as accounting
import c30e_e1_cache_compare as cache_compare
import c30e_e1_cache_execution as cache_execution
import c30e_e1_qual_capture as qual
import c30e_e1_resource_policy as resource_policy
from c30e_e1_execution import device_error_line
from c30e_e1_memory import run_monitored
from c30e_e1_supervised_runner import (campaign_decision, campaign_files,
                                       campaign_lock, host, observer_cleanup_problem,
                                       outside, save, sha256, snapshot_digest,
                                       stale_processes, sync_directory, target_runtime,
                                       valid_id)

SHAPE_BASE = {"layers": 40, "logit_rows": 1, "topk": 8, "kv_heads": 2,
              "head_dim": 256, "kv_bytes": 2, "rec_cells": 524288,
              "conv_cells": 24576, "vocab": 248320, "experts": 256,
              "attention_layers": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
              "routed_layers": list(range(40))}
ORDER = ["cold_off", "cold_on", "cold_on", "warm_on", "warm_on"]
KIND_SUFFIX = ["cold-off", "cold-on-1", "cold-on-2", "warm-on-1", "warm-on-2"]
READINESS_CONTRACT = "r2r3a-ten-spec-readiness-v1"
TARGET_POLICY_CONTRACT = "relaxed-pressure-aware-target-v1"
REVIEWED_READINESS_RECORD = (REPO / "docs" / "experiments"
                             / "C30E_E1_R2R3A_READINESS_V3_20261210.json")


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


def validate_spec(spec, fresh=True):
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
        if not p.is_absolute() or (fresh and os.path.lexists(p)):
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
            specs.append({"run_id": cid, "arm": arm, "kind": ORDER[idx],
                          "order": {s["run_id"]: s["order"]
                                    for s in expected_sequence()}[cid],
                          "spec": str(path),
                          "spec_sha256": sha256(path),
                          "env_sha256": hashlib.sha256(json.dumps(
                              spec["env"], sort_keys=True).encode()).hexdigest()})
    readiness = {"evidence_root": str(root), "campaign_id": "r2r3a-20261210",
                 "readiness_contract": READINESS_CONTRACT,
                 "target_policy_contract": TARGET_POLICY_CONTRACT,
                 "comparison_labels": [p[0] for p in comparison_pairs()],
                 "target_arms_executed": 0,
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


def comparison_pairs():
    """The closed set of immediate/final comparisons, fixed order per arm."""
    pairs = []
    for arm in ("cpu", "metal"):
        off, on1, on2, w1, w2 = (run_id_for(arm, i) for i in range(5))
        for key in ("pre", "end65", "end66"):
            pairs.append((f"{arm}-off-vs-on1-{key}", off, key, on1, key, "exact"))
            pairs.append((f"{arm}-on1-vs-on2-{key}", on1, key, on2, key, "exact"))
            if key == "pre":
                pairs.append((f"{arm}-on1pre-vs-w1post", on1, "pre", w1, "post",
                              "prefix_absent_ok"))
                pairs.append((f"{arm}-on1pre-vs-w2post", on1, "pre", w2, "post",
                              "prefix_absent_ok"))
                pairs.append((f"{arm}-w1post-vs-w2post", w1, "post", w2, "post", "exact"))
            else:
                pairs.append((f"{arm}-on1-vs-w1-{key}", on1, key, w1, key, "exact"))
                pairs.append((f"{arm}-on1-vs-w2-{key}", on1, key, w2, key, "exact"))
                pairs.append((f"{arm}-w1-vs-w2-{key}", w1, key, w2, key, "exact"))
        pairs.append((f"{arm}-cache-objects-cold1-cold2", on1, None, on2, None, "objects"))
    return pairs


def reviewed_readiness_sha256(record_path=None):
    """Independently reviewed readiness SHA-256 from the committed V2 record."""
    doc = json.loads(Path(record_path or REVIEWED_READINESS_RECORD).read_text())
    return doc["readiness_v3"]["sha256"]


def readiness_anchor_problems(path, record_path=None):
    """Anchor a readiness file to the reviewed V2 record hash."""
    try:
        expected = reviewed_readiness_sha256(record_path)
    except (OSError, ValueError, KeyError, TypeError):
        return ["reviewed readiness record unreadable"]
    if sha256(path) != expected:
        return ["readiness sha256 not anchored to reviewed record"]
    return []


def next_arm_problems(ledger, order):
    """Next arm ordinal must equal the number of previously settled arms."""
    settled = sum(1 for a in ledger.get("arms", []) if a.get("status") == "valid")
    if order != settled:
        return ["next arm ordinal != settled arm count"]
    return []


def due_comparison_problems(root, ledger):
    """Every comparison whose both arms are settled must be complete/valid."""
    settled = {a["run_id"] for a in ledger.get("arms", []) if a.get("status") == "valid"}
    comparisons = ledger.get("comparisons") or {}
    problems = []
    for label, a_run, _ak, b_run, _bk, _routes in comparison_pairs():
        if a_run not in settled or b_run not in settled:
            continue
        item = comparisons.get(label)
        if not isinstance(item, dict) or item.get("equal") is not True:
            problems.append("due comparison missing or unequal:" + label)
            continue
        report = Path(root) / "comparisons" / f"{label}.json"
        if not report.is_file() or sha256(report) != item.get("report_sha256"):
            problems.append("due comparison report not hash-bound:" + label)
    return problems


def load_readiness(path, next_run_id=None, **_legacy):
    """Bind execution to the reviewed ten-spec manifest, not to a supplied spec.

    Immutable identities are validated for all ten specs. Capture freshness
    is enforced only for ``next_run_id`` (the next unexecuted arm); completed
    arms legitimately have capture files present.
    """
    doc = json.loads(Path(path).read_text())
    root = Path(doc["evidence_root"]).resolve()
    seq = expected_sequence()
    problems = []
    if root.is_relative_to(REPO):
        problems.append("readiness root inside checkout")
    if doc.get("readiness_contract") != READINESS_CONTRACT:
        problems.append("readiness contract mismatch")
    if doc.get("campaign_id") != "r2r3a-20261210" or doc.get("order") != seq:
        problems.append("readiness order mismatch")
    if doc.get("comparison_labels") != [p[0] for p in comparison_pairs()]:
        problems.append("readiness comparison set mismatch")
    arms = doc.get("arms")
    if not isinstance(arms, list) or len(arms) != len(seq):
        problems.append("readiness arm count mismatch")
        return doc, problems
    prefix = root / "prefix66.json"
    if sha256(prefix) != doc.get("prefix66_sha256"):
        problems.append("readiness prefix binding mismatch")
    snap = Path(doc.get("snapshot", ""))
    if not outside(snap) or not snap.is_dir() or snapshot_digest(snap) != doc.get("snapshot_sha256"):
        problems.append("readiness snapshot binding mismatch")
    binaries = doc.get("binaries") or {}
    by_id = {s["run_id"]: s for s in seq}
    for i, entry in enumerate(arms):
        want = seq[i]
        if (entry.get("run_id") != want["run_id"] or entry.get("arm") != want["arm"]
                or entry.get("kind") != want["kind"] or entry.get("order") != want["order"]):
            problems.append(f"readiness order entry {i}")
            continue
        spec_path = root / "specs" / f"{want['run_id']}.json"
        if Path(entry.get("spec", "")).resolve() != spec_path or not spec_path.is_file():
            problems.append(f"readiness spec path {want['run_id']}")
            continue
        if sha256(spec_path) != entry.get("spec_sha256"):
            problems.append(f"readiness spec hash {want['run_id']}")
            continue
        try:
            spec = json.loads(spec_path.read_text())
        except (OSError, ValueError):
            problems.append(f"readiness spec unreadable {want['run_id']}")
            continue
        core, errors = validate_spec(spec, fresh=(want["run_id"] == next_run_id))
        if errors or core is None:
            problems.append(f"readiness spec invalid {want['run_id']}")
            continue
        if entry.get("env_sha256") != hashlib.sha256(json.dumps(
                spec["env"], sort_keys=True).encode()).hexdigest():
            problems.append(f"readiness env hash {want['run_id']}")
        bind = binaries.get(spec["arm"]) or {}
        if (Path(spec["binary"]).resolve() != Path(bind.get("path", "")).resolve()
                or spec["binary_sha256"] != bind.get("sha256")):
            problems.append(f"readiness binary binding {want['run_id']}")
        if (str(spec["snapshot"]) != str(snap)
                or spec["snapshot_sha256"] != doc.get("snapshot_sha256")):
            problems.append(f"readiness snapshot binding {want['run_id']}")
        if spec["prefix"]["sha256"] != doc.get("prefix66_sha256"):
            problems.append(f"readiness prefix binding {want['run_id']}")
        if spec["order"] != by_id[spec["run_id"]]["order"]:
            problems.append(f"readiness spec order {want['run_id']}")
    sizes = doc.get("capture_expected_bytes") or {}
    if any(not isinstance(sizes.get(k), int) or sizes[k] <= 0 for k in
           ("pre", "post", "end65", "end66")):
        problems.append("readiness storage binding missing")
    return doc, problems


def freeze_target_policy(ledger, persist):
    """Freeze the approved relaxed pressure-aware target contract.

    Strict selection is deliberately not used here: strict profiles have no
    native NORMAL/WARN/CRITICAL requirement and could bypass it. The frozen
    gate requires both native mechanisms, stable pre-admission and a baseline-
    derived swap ceiling, and is reused unchanged for all ten arms.
    """
    frozen = ledger.get("resource_policy")
    if frozen is None:
        with resource_policy.pressure_observation() as observation:
            if not observation.available or observation.state != "normal":
                return None, {"reason": "relaxed target requires NORMAL native pressure"}
            gate = resource_policy.relaxed_profile()
            decision = resource_policy.stable_pre_admission(host, observation, gate)
            if not decision["ok"]:
                return None, {"reason": "relaxed target pre-admission failed",
                              "pre_admission": decision}
            baseline_swap = decision["samples"][-1]["swap"]
            gate["swap_limit"] = resource_policy.relaxed_swap_limit(baseline_swap)
            gate["contract"] = TARGET_POLICY_CONTRACT
            ledger["resource_policy"] = {
                "kind": "target", "gate": gate,
                "decision": {**decision, "baseline_swap_mib": baseline_swap},
                "frozen_at": "campaign", "campaign_frozen": True,
                "observation_contract": TARGET_POLICY_CONTRACT,
                "policy_source_sha256": sha256(HERE / "c30e_e1_resource_policy.py"),
                "native_observation": {"available": True, "state": observation.state},
            }
            persist()
            return gate, ledger["resource_policy"]["decision"]
    if (not isinstance(frozen, dict) or frozen.get("kind") != "target"
            or frozen.get("observation_contract") != TARGET_POLICY_CONTRACT
            or frozen.get("policy_source_sha256") != sha256(HERE / "c30e_e1_resource_policy.py")):
        return None, {"reason": "frozen target policy contract mismatch"}
    gate = frozen.get("gate")
    decision = frozen.get("decision")
    admitted = decision.get("ok") if isinstance(decision, dict) else None
    if admitted is None:
        admitted = (decision.get("pre_admission") or {}).get("ok") \
            if isinstance(decision, dict) else None
    if (not isinstance(gate, dict) or not isinstance(decision, dict)
            or gate.get("name") != resource_policy.RELAXED_DARWIN["name"]
            or gate.get("require_pressure_normal") is not True
            or not gate.get("swap_limit") or gate.get("contract") != TARGET_POLICY_CONTRACT
            or admitted is not True
            or (frozen.get("native_observation") or {}).get("state") != "normal"):
        return None, {"reason": "frozen target policy is not the relaxed pressure-aware contract"}
    return gate, decision


def imported_metal_source_ok(root, entry):
    """Verify the sole reviewed V3 import against independent committed hashes."""
    source = run_id_for("metal", 1)
    directory = root / "arms" / source
    path = directory / "revalidation-verdict.json"
    records = REVIEWED_READINESS_RECORD.parent
    try:
        result = json.loads((records / "C30E_E1_R2R3A_V3_RESULTS_20261210.json").read_text())
        analysis = json.loads((records / "C30E_E1_R2R3A_MIXED_HOOK_ANALYSIS_20261210.json").read_text())
        anchor = analysis["retained_artifacts_applicable"]["independently_revalidated_arm6"]
        if (entry["run_id"] != source or entry["status"] != "valid"
                or entry["imported"] is not True
                or Path(entry["evidence_dir"]) != directory
                or Path(entry["recovery_verdict_path"]) != path
                or not sha256(path) == entry["verdict_sha256"] == anchor["verdict_sha256"]):
            return False
        for name in ("manifest.json", "verdict.json", "arm.log", "memory.jsonl"):
            if sha256(directory / name) != result["artifacts_sha256"][f"arms/{source}/{name}"]:
                return False
        original = json.loads((directory / "verdict.json").read_text())
        derived = json.loads(path.read_text())
        spec = root / "specs" / f"{source}.json"
        captures = derived["capture_sha256"]
        # The reviewed original verdict binds the monitor, including observer
        # and process cleanup. Its only failure was accounting attribution.
        return (original["valid"] is False and original["run_id"] == source
                and original["problems"] == ["accounting reconciliation failed"]
                and original["execution"]["qualified"] is True
                and not observer_cleanup_problem(original["monitor"])
                and derived["valid"] is True and derived["run_id"] == source
                and derived["accounting_revalidation"]["pass"] is True
                and sha256(directory / "verdict.json") == derived["original_verdict_sha256"]
                == entry["original_verdict_sha256"]
                and derived["log_sha256"] == original["execution"]["log_sha256"]
                and sha256(spec) == derived["spec_sha256"] == original["spec_sha256"]
                and captures == original["execution"]["capture_sha256"]
                and set(captures) == {"pre", "end65", "end66"}
                and all(sha256(directory / "captures" / f"{key}.bin") == digest
                        for key, digest in captures.items())
                and cache_inventory(root / "cache" / source) == original["cache_after"]
                and len(original["cache_after"]) == 1)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def warm_source_ok(root, arm, cache, ledger):
    source = run_id_for(arm, 1)
    directory = root / "arms" / source
    cache_dir = root / "cache" / source
    if cache != {"source_run_id": source, "dir": str(cache_dir)}:
        return False
    entries = [a for a in ledger.get("arms", []) if a.get("run_id") == source]
    if len(entries) != 1 or entries[0].get("status") != "valid":
        return False
    entry = entries[0]
    if entry.get("imported"):
        return arm == "metal" and imported_metal_source_ok(root, entry)
    try:
        verdict = directory / "verdict.json"
        doc = json.loads(verdict.read_text())
        return (doc["valid"] is True and doc["run_id"] == source
                and sha256(verdict) == entry["verdict_sha256"] == sha256(directory / "manifest.json")
                and len(doc["cache_after"]) == 1
                and cache_inventory(cache_dir) == doc["cache_after"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prelaunch_problems(spec, core, outdir, readiness, ledger=None):
    """Everything that can block a launch is checked before run_monitored."""
    problems = []
    rid = core["run_id"]
    seq = {s["run_id"]: s for s in expected_sequence()}
    # run_arm creates the empty captures directory before this check; only
    # pre-existing *other* content makes an evidence directory stale.
    stale_entries = [p for p in outdir.iterdir() if p.name != "captures"] \
        if outdir.is_dir() else []
    if stale_entries:
        problems.append("evidence directory not fresh")
    binary = Path(spec["binary"])
    if (sha256(binary) != spec.get("binary_sha256")
            or sha256(binary) != (readiness["binaries"].get(core["arm"]) or {}).get("sha256")):
        problems.append("binary identity not bound")
    if (snapshot_digest(spec["snapshot"]) != spec.get("snapshot_sha256")
            or spec["snapshot_sha256"] != readiness.get("snapshot_sha256")):
        problems.append("snapshot identity not bound")
    if spec["prefix"]["sha256"] != readiness.get("prefix66_sha256"):
        problems.append("prefix identity not bound")
    for key, shape in spec["capture_specs"].items():
        path = Path(spec["captures"][key])
        if not path.is_absolute() or os.path.lexists(path):
            problems.append("capture path not fresh:" + key)
            continue
        try:
            qual.preflight(path, shape)
        except (OSError, ValueError):
            problems.append("capture preflight failed:" + key)
    required_total = 10 * sum(readiness["capture_expected_bytes"].values())
    root = Path(readiness["evidence_root"])
    if shutil.disk_usage(root).free < required_total + (1 << 28):
        problems.append("aggregate storage unavailable")
    if stale_processes():
        problems.append("stale process before launch")
    cache_dir = Path(spec["cache"]["dir"])
    if core["kind"] == "warm_on":
        if not warm_source_ok(root, core["arm"], spec["cache"], ledger or {}):
            problems.append("warm cache object not bound to source")
    else:
        if cache_dir.name != rid or cache_inventory(cache_dir):
            problems.append("cold cache dir not fresh/owned")
    if seq[rid]["order"] != spec["order"]:
        problems.append("spec order not bound")
    return problems


def run_due_comparisons(root, ledger, ledger_path, persist):
    """Compare as soon as each pair's second artifact is valid; stop on mismatch."""
    settled = {a["run_id"] for a in ledger["arms"] if a.get("status") == "valid"}
    comparisons = ledger.setdefault("comparisons", {})
    reports = root / "comparisons"
    reports.mkdir(exist_ok=True)
    for label, a_run, a_key, b_run, b_key, routes in comparison_pairs():
        if label in comparisons or a_run not in settled or b_run not in settled:
            continue
        if routes == "objects":
            _, ma = load_arm(root, a_run)
            _, mb = load_arm(root, b_run)
            rep = {"equal": [(c["name"], c["sha256"], c["bytes"]) for c in ma["cache_after"]]
                   == [(c["name"], c["sha256"], c["bytes"]) for c in mb["cache_after"]],
                   "routes_mode": "objects", "label": label, "mismatches": [],
                   "mismatch_count": 0, "kinds": {}}
        else:
            sa, ma = load_arm(root, a_run)
            sb, mb = load_arm(root, b_run)
            rep = cache_compare.compare_captures(
                root / "arms" / a_run / "captures" / f"{a_key}.bin",
                sa["capture_specs"][a_key],
                root / "arms" / b_run / "captures" / f"{b_key}.bin",
                sb["capture_specs"][b_key], routes=routes, label=label)
        safe = cache_compare.safe_summary(rep) if "kinds" in rep and routes != "objects" \
            else {"label": label, "equal": rep["equal"], "routes_mode": rep["routes_mode"],
                  "mismatch_count": rep["mismatch_count"], "mismatches": rep["mismatches"]}
        path = reports / f"{label}.json"
        save(path, rep)
        comparisons[label] = {"equal": rep["equal"], "summary": safe,
                              "report_sha256": sha256(path)}
        persist()
        if not rep["equal"]:
            ledger["aborted"] = True
            ledger["abort_reason"] = [f"comparison mismatch:{label}"]
            ledger["failed_arm"] = b_run
            persist()
            print("COMPARISON MISMATCH " + label, file=sys.stderr)
            return 1
    return 0


def run_arm(spec, core, outdir, campaign, ledger_path, gate, ledger, readiness):
    """Launch only after every pre-launch problem check has passed."""
    arm_record = {"run_id": core["run_id"], "evidence_dir": str(outdir),
                  "status": "started"}
    ledger["arms"].append(arm_record)
    save(ledger_path, ledger)
    outdir.mkdir(parents=True, exist_ok=False)
    (outdir / "captures").mkdir()
    kind = core["kind"]
    result = {"run_id": core["run_id"], "arm": core["arm"], "kind": kind,
              "spec_sha256": sha256(Path(spec["spec_path"])) if "spec_path" in spec else None,
              "mode": "cache-target", "gate": gate["name"],
              "engine_started": False}

    def finish():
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

    # Phase 1: no process may be spawned if any of this fails.
    problems = prelaunch_problems(spec, core, outdir, readiness, ledger=ledger)
    if problems:
        return finish()

    kind = core["kind"]
    cache_dir = Path(spec["cache"]["dir"])
    before_cache = cache_inventory(cache_dir) if kind == "warm_on" else []
    identity_before = {"binary": sha256(spec["binary"]),
                       "snapshot": snapshot_digest(spec["snapshot"]),
                       "prefix": sha256(spec["prefix"]["path"])}
    result["identity_before"] = identity_before
    result["cache_before"] = before_cache
    log, obs = outdir / "arm.log", outdir / "memory.jsonl"
    try:
        result["engine_started"] = True
        mon = run_monitored(
            spec["argv"], env=spec["env"], log=log, observations=obs,
            arm=f"r2r3a-{core['run_id']}", timeout=gate["timeout"],
            interval=0.5, swap_growth=gate.get("swap_growth"),
            swap_limit=gate.get("swap_limit"), admission_swap=gate["admission_swap"],
            policy=gate, stop_on_log=device_error_line)
        result["monitor"] = mon
        if mon["exit"] != 0 or mon["stop"]:
            problems.append("monitor failure")
        cleanup_problem = observer_cleanup_problem(mon)
        if cleanup_problem:
            problems.append(cleanup_problem)
        if mon["cleanup"].get("live_children_after_signals") or mon["cleanup"].get("signals"):
            problems.append("cleanup not verified")
        if any(device_error_line(line) for line in log.read_bytes().splitlines()):
            problems.append("device error in owned log")

        expected_caps = ("post", "end65", "end66") if kind == "warm_on" \
            else ("pre", "end65", "end66")
        absent_caps = ("pre",) if kind == "warm_on" else ("post",)
        result["captures"] = {}
        for key in expected_caps:
            p = Path(spec["captures"][key])
            if not p.is_file():
                problems.append(f"capture missing {key}")
            else:
                checked = qual.validate(p, spec["capture_specs"][key])
                result["captures"][key] = checked
                if not checked.get("complete"):
                    problems.append(f"capture incomplete {key}")
        for key in absent_caps:
            if Path(spec["captures"][key]).exists():
                problems.append(f"unexpected capture {key}")
        after_cache = cache_inventory(cache_dir)
        result["cache_after"] = after_cache
        if kind == "warm_on":
            if [(c["name"], c["sha256"]) for c in after_cache] != \
                    [(c["name"], c["sha256"]) for c in before_cache]:
                problems.append("cache object changed across warm reader")
        elif len(after_cache) != 1:
            problems.append("cold cache object count != 1")

        # Effective execution: an IQ2 report marker alone never qualifies.
        capture_hashes = {key: sha256(Path(spec["captures"][key]))
                          for key in expected_caps
                          if Path(spec["captures"][key]).is_file()}
        execution = cache_execution.evidence(
            log, mon, arm=core["arm"], kind=kind,
            binary_sha256=identity_before["binary"], captures=capture_hashes,
            positions=spec["prefix"]["positions"])
        result["execution"] = execution
        if not execution["qualified"]:
            problems.append("effective execution evidence failed")

        text = log.read_text(errors="replace") if log.exists() else ""
        instrumented, regions = accounting.parse_exec(text)
        acct = accounting.reconcile(
            kind, instrumented, regions, accounting.parse_events(text),
            iq2_present="[qwen36 c30e-e1-iq2]" in text, arm=core["arm"],
            execution_qualified=execution["qualified"],
            decode_gpu_layer_calls=execution.get("decode_gpu_layer_calls"),
            bypass_evidence=accounting.parse_metal_bypass(text))
        result["accounting"] = acct
        if not acct["pass"]:
            problems.append("accounting reconciliation failed")
        if (sha256(spec["binary"]) != identity_before["binary"]
                or snapshot_digest(spec["snapshot"]) != identity_before["snapshot"]):
            problems.append("identity changed during arm")
        if stale_processes():
            problems.append("stale process after arm")
    except BaseException as exc:
        result["error"] = type(exc).__name__
        problems.append("arm exception")
    return finish()


def arm_verdict_ok(root, arm):
    """Hash-bind a ledger arm; imported recovery arms bind their recovery verdict."""
    if arm.get("status") != "valid":
        return False
    if arm.get("imported"):
        if arm.get("run_id") == run_id_for("metal", 1):
            return imported_metal_source_ok(Path(root), arm)
        path = Path(arm.get("recovery_verdict_path", ""))
        if not path.is_file() or sha256(path) != arm.get("verdict_sha256"):
            return False
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
        return (doc.get("valid") is True and doc.get("imported") is True
                and doc.get("run_id") == arm.get("run_id")
                and doc.get("original_verdict_sha256") == arm.get("original_verdict_sha256"))
    verdict = Path(root) / "arms" / str(arm.get("run_id")) / "verdict.json"
    return verdict.is_file() and sha256(verdict) == arm.get("verdict_sha256")


def run_target(args):
    if not args.target_authorized:
        args.parser.error("target execution requires a separate --target-authorized decision")
    anchor = readiness_anchor_problems(args.readiness)
    if anchor:
        print("READINESS REFUSED: " + "; ".join(anchor), file=sys.stderr)
        return 2
    try:
        next_run_id = json.loads(args.spec.read_text()).get("run_id")
    except (OSError, ValueError, AttributeError):
        next_run_id = None
    readiness, rproblems = load_readiness(args.readiness, next_run_id=next_run_id)
    if rproblems:
        print("READINESS REFUSED: " + "; ".join(rproblems), file=sys.stderr)
        return 2
    spec = json.loads(args.spec.read_text())
    core, errors = validate_spec(spec)
    if errors:
        print("SPEC INVALID: " + "; ".join(errors), file=sys.stderr)
        return 2
    seq = expected_sequence()
    entry = next((s for s in seq if s["run_id"] == core["run_id"]), None)
    if entry is None or spec["order"] != entry["order"]:
        print("SPEC REFUSED: run_id/order not in reviewed manifest", file=sys.stderr)
        return 2
    bound = readiness["arms"][entry["order"]]
    if (Path(bound["spec"]).resolve() != args.spec.resolve()
            or sha256(args.spec) != bound["spec_sha256"]):
        print("SPEC REFUSED: supplied spec is not the readiness-bound artifact", file=sys.stderr)
        return 2
    root = Path(readiness["evidence_root"]).resolve()
    if getattr(args, "recovery", False):
        # Recovery relocates only the campaign ledger directory; specs,
        # capture/cache paths and all computational settings are unchanged.
        campaign = (root / "campaign-recovery").resolve()
        if str(campaign) != str(args.campaign.resolve()):
            args.parser.error("--campaign must be the recovery campaign directory")
    else:
        campaign = Path(spec["campaign_dir"]).resolve()
        canonical = root / "campaign"
        if str(campaign) != str(canonical) or str(campaign) != str(args.campaign.resolve()):
            args.parser.error("--campaign must be the readiness-bound canonical directory")
    target_runtime()
    outdir = campaign.parent / "arms" / core["run_id"]
    if os.path.lexists(outdir) and any(outdir.iterdir()):
        print("ARM REFUSED: evidence directory not fresh", file=sys.stderr)
        return 2
    campaign.mkdir(mode=0o700, exist_ok=True)
    ledger_path, lock_path = campaign_files(campaign)
    identity = {"campaign_id": spec["campaign_id"], "mode": "cache-target",
                "directory": str(campaign)}
    with campaign_lock(lock_path, core["run_id"]):
        ledger = json.loads(ledger_path.read_text()) if os.path.lexists(ledger_path) else \
            {**identity, "aborted": False, "abort_reason": None, "arms": [],
             "resource_policy": None, "comparisons": {}}
        prior = [a["run_id"] for a in ledger["arms"]]
        if prior != [s["run_id"] for s in seq[:len(prior)]]:
            print("CAMPAIGN REFUSED: exact ten-arm order broken", file=sys.stderr)
            return 2
        for arm in ledger["arms"]:
            if not arm_verdict_ok(campaign.parent, arm):
                print("CAMPAIGN REFUSED: prior arm verdict not hash-bound", file=sys.stderr)
                return 2
        if (next_arm_problems(ledger, entry["order"])
                or next_arm_problems(ledger, spec["order"])):
            print("CAMPAIGN REFUSED: next arm ordinal != settled arm count", file=sys.stderr)
            return 2
        due = due_comparison_problems(campaign.parent, ledger)
        if due:
            print("CAMPAIGN REFUSED: previously due comparisons incomplete: "
                  + "; ".join(due), file=sys.stderr)
            return 2
        problem = campaign_decision(
            ledger, identity, core["run_id"], outdir,
            dependency={"requires_all": spec["requires_all"]} if spec["requires_all"] else None)
        if problem:
            print(f"CAMPAIGN REFUSED: {problem}", file=sys.stderr)
            return 2

        def persist():
            save(ledger_path, ledger)

        gate, decision = freeze_target_policy(ledger, persist)
        if gate is None:
            print("CAMPAIGN REFUSED: " + str((decision or {}).get("reason", "no target gate")),
                  file=sys.stderr)
            return 2
        bound_spec = dict(spec)
        bound_spec["spec_path"] = str(args.spec.resolve())
        rc = run_arm(bound_spec, core, outdir, campaign, ledger_path, gate, ledger, readiness)
        if rc:
            return rc
        return run_due_comparisons(campaign.parent, ledger, ledger_path, persist)


def load_arm(root, run_id):
    manifest = json.loads((root / "arms" / run_id / "manifest.json").read_text())
    spec = json.loads((root / "specs" / f"{run_id}.json").read_text())
    return spec, manifest


def finalize_problems(root, ledger, readiness):
    """Ten hash-bound valid arms and all immediate comparisons are mandatory."""
    problems = []
    seq = expected_sequence()
    arms = ledger.get("arms")
    if not isinstance(arms, list) or len(arms) != 10:
        return ["ledger does not have ten arms"]
    if [a.get("run_id") for a in arms] != [s["run_id"] for s in seq]:
        problems.append("ledger order differs from reviewed manifest")
    for arm in arms:
        rid = arm.get("run_id")
        if not arm_verdict_ok(root, arm):
            problems.append("arm not valid or not hash-bound:" + str(rid))
    bound = {a["run_id"]: a for a in readiness["arms"]}
    for arm in arms:
        entry = bound.get(arm.get("run_id"))
        if entry is None or sha256(root / "specs" / f"{arm['run_id']}.json") != \
                entry.get("spec_sha256"):
            problems.append("arm spec not readiness-bound:" + str(arm.get("run_id")))
    comparisons = ledger.get("comparisons") or {}
    for label, *_ in comparison_pairs():
        item = comparisons.get(label)
        if not isinstance(item, dict) or item.get("equal") is not True:
            problems.append("comparison missing or unequal:" + label)
            continue
        path = root / "comparisons" / f"{label}.json"
        if not path.is_file() or sha256(path) != item.get("report_sha256"):
            problems.append("comparison report not hash-bound:" + label)
    if ledger.get("aborted") is True:
        problems.append("campaign ledger is aborted")
    if (ledger.get("resource_policy") or {}).get("observation_contract") != TARGET_POLICY_CONTRACT:
        problems.append("frozen target policy contract missing")
    return problems


def finalize(args):
    root = args.evidence_root.resolve()
    anchor = readiness_anchor_problems(args.readiness)
    if anchor:
        print("READINESS REFUSED: " + "; ".join(anchor), file=sys.stderr)
        return 2
    readiness, rproblems = load_readiness(args.readiness)
    if rproblems:
        print("READINESS REFUSED: " + "; ".join(rproblems), file=sys.stderr)
        return 2
    campaign = root / ("campaign-recovery" if getattr(args, "recovery", False) else "campaign")
    ledger_path, _ = campaign_files(campaign)
    if not ledger_path.is_file():
        print("FINALIZE REFUSED: no campaign ledger", file=sys.stderr)
        return 2
    ledger = json.loads(ledger_path.read_text())
    problems = finalize_problems(root, ledger, readiness)
    if problems:
        print("FINALIZE REFUSED: " + "; ".join(problems), file=sys.stderr)
        return 2
    results = {label: (ledger["comparisons"][label]["summary"])
               for label, *_ in comparison_pairs()}
    report = {"equal": True, "comparisons": results,
              "assertions": accounting.assertion_enumeration(),
              "assertions_enumerated": len(accounting.assertion_enumeration()),
              "finalize_binding": {"readiness_contract": READINESS_CONTRACT,
                                   "target_policy_contract": TARGET_POLICY_CONTRACT,
                                   "arms": len(ledger["arms"]),
                                   "comparisons": len(results)}}
    out = root / "campaign-comparison.json"
    save(out, report)
    print(json.dumps({"equal": True, "comparisons": len(results),
                      "report_sha256": sha256(out)}, sort_keys=True))
    return 0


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
    p.add_argument("--readiness", type=Path, required=True)
    p.add_argument("--target-authorized", action="store_true")
    p.add_argument("--recovery", action="store_true")
    p.set_defaults(parser=ap, func=run_target)
    p = sub.add_parser("finalize")
    p.add_argument("--evidence-root", type=Path, required=True)
    p.add_argument("--readiness", type=Path, required=True)
    p.add_argument("--recovery", action="store_true")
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
