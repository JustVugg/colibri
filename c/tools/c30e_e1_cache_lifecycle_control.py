#!/usr/bin/env python3
"""Focused model-free sequential lifecycle control for the cache runner.

Demonstrates, without launching anything: a completed cold arm does not
block the next arm (freshness is enforced only for the next unexecuted arm),
the next ordinal equals the settled count, due comparisons gate the next
launch, the readiness file is anchored to the reviewed V2 sha256, and a
source with a ledger-bound valid=true verdict permits warm admission.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import c30e_e1_cache_controls as controls
import c30e_e1_cache_runner as runner


def save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        ap.error("--out must be outside the checkout")
    out.mkdir(parents=True, exist_ok=False)
    checks = []

    def check(ok, label):
        checks.append({"label": label, "pass": bool(ok)})
        print(("PASS " if ok else "FAIL ") + label)

    root, base_spec, _ = controls.fake_binding(out, "lifecycle")
    entries, specs = [], {}
    for i, entry in enumerate(runner.expected_sequence()):
        rid = entry["run_id"]
        built = runner.build_spec(
            evidence_root=root, arm=entry["arm"], idx=i % 5,
            binary=Path(base_spec["binary"]), snapshot=Path(base_spec["snapshot"]),
            prefix_path=Path(base_spec["prefix"]["path"]))
        specs[rid] = built
        path = root / "specs" / f"{rid}.json"
        save(path, built)
        entries.append({"run_id": rid, "arm": entry["arm"], "kind": entry["kind"],
                        "order": entry["order"], "spec": str(path),
                        "spec_sha256": runner.sha256(path),
                        "env_sha256": hashlib.sha256(
                            json.dumps(built["env"], sort_keys=True).encode()).hexdigest()})
    readiness = {"evidence_root": str(root), "campaign_id": "r2r3a-20261210",
                 "readiness_contract": runner.READINESS_CONTRACT,
                 "target_policy_contract": runner.TARGET_POLICY_CONTRACT,
                 "comparison_labels": [p[0] for p in runner.comparison_pairs()],
                 "arms": entries, "order": runner.expected_sequence(),
                 "prefix66_sha256": runner.sha256(root / "prefix66.json"),
                 "snapshot": str(base_spec["snapshot"]),
                 "snapshot_sha256": base_spec["snapshot_sha256"],
                 "binaries": {a: {"path": str(base_spec["binary"]),
                                  "sha256": runner.sha256(base_spec["binary"])}
                              for a in ("cpu", "metal")},
                 "capture_expected_bytes": {k: 1 for k in ("pre", "post", "end65", "end66")}}
    rpath = out / "readiness.json"
    save(rpath, readiness)

    # Anchor: synthetic reviewed record binding this readiness file.
    record = out / "reviewed-record.json"
    save(record, {"readiness": {"sha256": runner.sha256(rpath)}})
    check(runner.readiness_anchor_problems(rpath, record) == [],
          "readiness anchored to reviewed sha256")
    mut = out / "readiness-mutated.json"
    save(mut, {**readiness, "campaign_id": "other"})
    check(runner.readiness_anchor_problems(mut, record) != [],
          "unanchored readiness mutation rejected")
    # The real reviewed record must hash-anchor the real v2 readiness file.
    real_root = Path("/Users/creemac/colibri/c30e-e1-evidence/r2-r3a-review-fixes-20261210")
    real_ready = real_root / "readiness.json"
    check(real_ready.is_file()
          and runner.readiness_anchor_problems(real_ready) == [],
          "real v2 readiness matches independently reviewed sha256")

    # Completed cold_off (order 0) and cold_on-1 (order 1): capture files exist.
    for rid in ("r2r3a-cpu-cold-off", "r2r3a-cpu-cold-on-1"):
        cap = Path(specs[rid]["captures"]["pre"])
        cap.parent.mkdir(parents=True, exist_ok=True)
        cap.write_bytes(b"completed-capture")
    _, probs = runner.load_readiness(rpath, next_run_id="r2r3a-cpu-cold-on-2")
    check(probs == [], "completed cold arms do not block next arm readiness")
    _, probs = runner.load_readiness(rpath, next_run_id="r2r3a-cpu-cold-off")
    check(any("invalid" in p for p in probs),
          "freshness still enforced for the next unexecuted arm")

    # Ledger with the two settled arms; verdicts hash-bound.
    arms = []
    for rid in ("r2r3a-cpu-cold-off", "r2r3a-cpu-cold-on-1"):
        vdir = root / "arms" / rid
        vdir.mkdir(parents=True, exist_ok=True)
        cache_after = []
        if rid.endswith("cold-on-1"):
            objdir = root / "cache" / rid
            objdir.mkdir(parents=True, exist_ok=True)
            (objdir / "cache-object").write_bytes(b"cached-object")
            inv = runner.cache_inventory(objdir)
            cache_after = inv
        verdict = {"run_id": rid, "valid": True, "cache_after": cache_after}
        save(vdir / "verdict.json", verdict)
        save(vdir / "manifest.json", verdict)
        arms.append({"run_id": rid, "status": "valid",
                     "verdict_sha256": runner.sha256(vdir / "verdict.json")})
    ledger = {"arms": arms, "comparisons": {}}
    check(runner.next_arm_problems(ledger, 2) == [],
          "next ordinal equals settled count (2)")
    check(runner.next_arm_problems(ledger, 3) != [],
          "skipped ordinal rejected")
    check(runner.due_comparison_problems(root, ledger) != [],
          "missing due comparisons block next launch")
    for label, a, _ak, b, _bk, _r in runner.comparison_pairs():
        if a in {x["run_id"] for x in arms} and b in {x["run_id"] for x in arms}:
            rep = root / "comparisons" / f"{label}.json"
            save(rep, {"label": label, "equal": True})
            ledger["comparisons"][label] = {
                "equal": True, "report_sha256": runner.sha256(rep)}
    check(runner.due_comparison_problems(root, ledger) == [],
          "completed due comparisons permit next launch")

    # Warm admission from the valid cold-on-1 source.
    real_disk = runner.shutil.disk_usage

    class Big:
        free = 1 << 40
    runner.shutil.disk_usage = lambda _p: Big()
    warm = specs["r2r3a-cpu-warm-on-1"]
    wcore, werr = runner.validate_spec(warm, fresh=False)
    check(not werr, "warm spec valid")
    wout = root / "arms" / warm["run_id"]
    (wout / "captures").mkdir(parents=True, exist_ok=True)
    try:
        probs = runner.prelaunch_problems(warm, wcore, wout, readiness, ledger=ledger)
        check(probs == [], "valid cold source permits warm admission")
        verdict = json.loads((root / "arms" / "r2r3a-cpu-cold-on-1" / "verdict.json").read_text())
        verdict["valid"] = False
        save(root / "arms" / "r2r3a-cpu-cold-on-1" / "verdict.json", verdict)
        save(root / "arms" / "r2r3a-cpu-cold-on-1" / "manifest.json", verdict)
        # Rebind ledger hash so only valid!=true can fail the check.
        ledger["arms"][1]["verdict_sha256"] = runner.sha256(
            root / "arms" / "r2r3a-cpu-cold-on-1" / "verdict.json")
        probs = runner.prelaunch_problems(warm, wcore, wout, readiness, ledger=ledger)
        check("warm cache object not bound to source" in probs,
              "valid=false source rejected for warm admission")
    finally:
        runner.shutil.disk_usage = real_disk

    valid = all(c["pass"] for c in checks)
    result = {"valid": valid, "checks": checks,
              "readiness_sha256": runner.sha256(rpath),
              "reviewed_record_sha256": runner.sha256(record)}
    save(out / "result.json", result)
    print("LIFECYCLE " + ("PASS" if valid else "FAIL"))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
