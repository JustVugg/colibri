#!/usr/bin/env python3
"""Summarize campaign abort/single-arm ownership controls (model-free)."""
import hashlib
import json
from pathlib import Path

ROOT = Path("/Users/creemac/colibri/c30e-e1-evidence/campaign-controls-20261208-v1")
CAMPAIGN = ROOT / "campaign"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


ledger = load(CAMPAIGN / "campaign.json")
r1 = load(next((ROOT / "arm-r1").glob("arm-control-*.json")))
r2 = load(next((ROOT / "arm-r2").glob("arm-control-*.json")))
fail = load(next((ROOT / "arm-fail").glob("arm-control-*.json")))
fail_abort = load(ROOT / "arm-fail/abort.json")
lock_refusal = load(CAMPAIGN / "refusal-campaign-control-r2-20261208-v1.json")
after_refusal = load(CAMPAIGN / "refusal-campaign-control-after-abort-20261208-v1.json")

checks = {
    "r1_valid": r1["valid"] is True and r1["structural_capture_valid"] is True
    and r1["monitor"]["stop"] is None,
    "r2_valid_after_r1": r2["valid"] is True and r2["run_id"] != r1["run_id"]
    and r2["core"]["capture_path"] != r1["core"]["capture_path"],
    "single_arm_lock_refusal": "campaign lock" in lock_refusal["reason"],
    "failed_arm_recorded_in_campaign": ledger["aborted"] is True
    and ledger["failed_arm"] == fail["run_id"]
    and any(a["status"] == "invalid" for a in ledger["arms"]),
    "abort_blocks_later_arm": "campaign aborted" in after_refusal["reason"]
    and not (ROOT / "arm-after-abort/abort.json").exists(),
    "abort_evidence_retained": fail_abort["partial_evidence_retained"] is True
    and (ROOT / "arm-fail/memory.jsonl").is_file(),
    "capture_digest_unchanged": r1["capture"]["file_sha256"]
    == "6dba8fa72e54b41c038287c46e33971be3a2f114dc138d7d34867012f4488b6d",
    "no_survivors": all(not a["monitor"]["cleanup"]["live_children_after_signals"]
                        for a in (r1, r2, fail)),
}
result = {"purpose": "campaign-wide abort and single-arm ownership model-free controls",
          "campaign_ledger_sha256": sha(CAMPAIGN / "campaign.json"),
          "checks": checks, "all_checks_pass": all(checks.values()),
          "campaign": ledger,
          "arms": [{"run_id": a["run_id"], "capture": a["core"]["capture_path"],
                    "status": next((x["status"] for x in ledger["arms"]
                                    if x["run_id"] == a["run_id"]), None)}
                   for a in (r1, r2, fail)]}
(ROOT / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps({"all_checks_pass": result["all_checks_pass"],
                  "failed": [k for k, v in checks.items() if not v]}, indent=2))
