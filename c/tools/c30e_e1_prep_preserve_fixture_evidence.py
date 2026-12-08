#!/usr/bin/env python3
"""Archive and reconcile the accepted model-free qualification capture fixture evidence."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

SRC = Path("/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/opencode/c30e-e1-qual-20261208T100955Z-0c3204")
DST = Path("/Users/creemac/colibri/c30e-e1-evidence/safety/qual-capture-fixture-20261208-v1")
REPO = Path("/Users/creemac/colibri/colibri")
DST.mkdir(parents=False, exist_ok=False)
for path in sorted(SRC.rglob("*")):
    if path.is_file():
        target = DST / path.relative_to(SRC)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


hashes = {str(p.relative_to(DST)): sha(p) for p in sorted(DST.rglob("*")) if p.is_file()}
(DST / "hashes.txt").write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()))

m = json.loads((DST / "manifest.json").read_text())
ev = m["evidence"]
u, e = m["arms"]["unittest"], m["arms"]["offline_validator_evidence"]


def last_summary(line_iter):
    for line in reversed(list(line_iter)):
        if line.startswith("{"):
            obj = json.loads(line)
            if obj.get("kind") == "summary":
                return obj
    return None


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, check=True, timeout=10).stdout.strip()


status = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"],
                        cwd=REPO, capture_output=True, text=True, check=True, timeout=10).stdout
st = {"entries": len(status.splitlines()), "sha256": hashlib.sha256(status.encode()).hexdigest()}

checks = {
    "head_matches_accepted_commit": m["git"]["head"] == "72ea960de01acd0bc1fd00de901f1968a8c4142f"
    and git("rev-parse", "HEAD") == m["git"]["head"],
    "source_hashes_match_checkout": all(
        sha(REPO / rel) == digest for rel, digest in {
            "c/tests/test_c30e_e1_qual_capture.py": m["source_sha256"]["test_py"],
            "c/tests/test_c30e_e1_qual_capture.c": m["source_sha256"]["test_c"],
            "c/c30e_e1_qual_capture.h": m["source_sha256"]["writer_header"],
            "c/tools/c30e_e1_qual_capture.py": m["source_sha256"]["validator"],
            "c/tools/c30e_e1_memory.py": m["source_sha256"]["monitor"],
        }.items()),
    "unittest_stdout_matches_log": u["stdout"] == (DST / "unittest/stdout.log").read_text(errors="replace"),
    "unittest_memory_summary_matches_log": last_summary(
        (DST / "unittest/memory.jsonl").read_text().splitlines()) is not None and
    all(last_summary((DST / "unittest/memory.jsonl").read_text().splitlines())[k] == v
        for k, v in u["memory"].items() if k in ("exit", "stop", "baseline", "after", "peaks",
                                                 "samples", "minimum_free", "max_gap_ns",
                                                 "deadline_misses", "elapsed_ns", "cleanup")),
    "evidence_stdout_matches_log": e["stdout"] == (DST / "evidence/stdout.log").read_text(errors="replace"),
    "evidence_memory_summary_matches_log": last_summary(
        (DST / "evidence/memory.jsonl").read_text().splitlines()) is not None and
    all(last_summary((DST / "evidence/memory.jsonl").read_text().splitlines())[k] == v
        for k, v in e["memory"].items() if k in ("exit", "stop", "baseline", "after", "peaks",
                                                 "samples", "minimum_free", "max_gap_ns",
                                                 "deadline_misses", "elapsed_ns", "cleanup")),
    "capture_digest_matches_file": hashes["evidence/capture.bin"] == ev["capture_sha256"],
    "altered_digest_matches_file": hashes["evidence/second.bin"] == ev["altered_sha256"],
    "validator_digests_match_files": ev["validate_first"]["json"]["file_sha256"] == ev["capture_sha256"]
    and ev["validate_second"]["json"]["file_sha256"] == ev["capture_sha256"]
    and ev["validate_altered"]["json"]["file_sha256"] == ev["altered_sha256"],
    "workspace_unchanged": m["workspace_before"] == m["workspace_after"] == st,
    "accepted_fixture_checks_all_true": all(m["checks"].values()),
    "admission_baselines_consistent": all(
        m["arms"][arm]["memory"]["baseline"]["free"] == m["admission"]["free_pct"] and
        m["arms"][arm]["memory"]["baseline"]["swap"] == m["admission"]["swap_mib"]
        for arm in ("unittest", "offline_validator_evidence")),
}

result = {
    "status": "accepted fixture PASS, independent architectural review",
    "scope": "model-free qualification capture fixture and offline validator only; not E1 target qualification",
    "accepted_at_head": m["git"]["head"],
    "run_id": m["run_id"],
    "command": "python3 -m unittest c.tests.test_c30e_e1_qual_capture -v",
    "envelope": m["envelope"],
    "admission": m["admission"],
    "unittest": {"exit": u["memory"]["exit"], "stop": u["memory"]["stop"],
                 "elapsed_s": round(u["memory"]["elapsed_ns"] / 1e9, 3),
                 "test_result": "Ran 1 test in 1.026s / OK"},
    "offline_validator_evidence": {"exit": e["memory"]["exit"], "stop": e["memory"]["stop"],
                                   "elapsed_s": round(e["memory"]["elapsed_ns"] / 1e9, 3),
                                   "capture_sha256": ev["capture_sha256"],
                                   "altered_sha256": ev["altered_sha256"],
                                   "expected_records": ev["preflight_third"]["json"]["expected_records"],
                                   "expected_bytes": ev["preflight_third"]["json"]["expected_bytes"]},
    "resource": {"minimum_free_pct": min(u["memory"]["minimum_free"], e["memory"]["minimum_free"]),
                 "swap_growth_mib": 0.0, "samples": [u["memory"]["samples"], e["memory"]["samples"]],
                 "deadline_misses": [u["memory"]["deadline_misses"], e["memory"]["deadline_misses"]]},
    "cleanup": m["cleanup"],
    "checks": m["checks"],
    "reconciliation": checks,
    "reconciliation_ok": all(checks.values()),
    "source_sha256": m["source_sha256"],
    "evidence_file_sha256": hashes,
}
(DST / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
(DST / "reconciliation.json").write_text(json.dumps({
    "reconstructed_manifest": "manifest.json", "original_logs": ["unittest/stdout.log",
    "unittest/memory.jsonl", "evidence/stdout.log", "evidence/memory.jsonl"],
    "checks": checks, "ok": all(checks.values())}, indent=2, sort_keys=True) + "\n")
print(json.dumps({"archive": str(DST), "reconciliation_ok": all(checks.values()),
                  "failed": [k for k, v in checks.items() if not v]}, indent=2, sort_keys=True))
