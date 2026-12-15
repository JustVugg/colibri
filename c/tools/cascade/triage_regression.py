"""Read-only source/fixture discrimination; no test rerun or result relabelling."""
import hashlib
import json
from pathlib import Path
import subprocess
from run_regression import ROOT, OUT


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    target = OUT / "regression-triage.json"
    assert not target.exists()
    summary = json.loads((OUT / "regression-summary.json").read_text())
    # The private location is from the preserved raw runner receipt.
    import os
    home = Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"
    matches = list(home.glob("cascade-regression-*/regression-cpu-raw.json"))
    receipts = [(p, json.loads(p.read_text())) for p in matches]
    raw_path, raw = next((p, r) for p, r in receipts
                        if digest(p.read_bytes()) == summary["raw_receipt_sha256"])
    private = raw_path.parent
    outcomes = json.loads((private / "python-outcomes.json").read_text())["outcomes"]
    negatives = [r for r in outcomes if r["status"] in ("failure", "error", "subtest_failure")]
    base = "ab98f29f8acef3a48dc37838c3d896c9acc9b908"
    files = sorted({r["id"].split("test_", 1)[1].split(".", 1)[0].split(")", 1)[0]
                    for r in negatives})
    source_checks = []
    for name in files:
        path = "c/tests/test_" + name + ".py"
        original = subprocess.check_output(["git", "show", base + ":" + path], cwd=ROOT)
        observed = (private / path).read_bytes()
        source_checks.append({"path": path, "integration_base_sha256": digest(original),
                              "private_snapshot_sha256": digest(observed),
                              "byte_identical_to_integration_base": original == observed})
    templates = []
    for name, expected in (
        ("mimo_v26_chat_template.jinja", "11ea52e156de38a458e6b7720ad45915d65b97d4ec979a09f55e3c9bd1b4d059"),
        ("qwen3_coder_chat_template.jinja", "5a38bfa05833266240066aedc497decc9b00cc0d3e3b8cceea98cf530196ab06")):
        path = "c/tests/fixtures/" + name
        observed = (private / path).read_bytes()
        baseline = subprocess.check_output(["git", "show", base + ":" + path], cwd=ROOT)
        templates.append({
            "path": path, "observed_sha256": digest(observed), "expected_test_sha256": expected,
            "integration_base_sha256": digest(baseline),
            "byte_identical_to_integration_base": observed == baseline,
            "LF_normalized_sha256": digest(observed.replace(b"\r\n", b"\n")),
            "LF_normalized_matches_expected": digest(observed.replace(b"\r\n", b"\n")) == expected,
            "CRLF_count": observed.count(b"\r\n")})
    groups = [
        {"ids": [r["id"] for r in negatives if "OmpThreadsForEveryEngineTest" in r["id"]],
         "observation": "Runner forced OMP_NUM_THREADS=2; tests expect default physical-core selection6.",
         "classification": "configured-environment conflict; no corrected rerun"},
        {"ids": [r["id"] for r in negatives if "FileNotFoundError" in r["detail"]],
         "observation": "Five setup-class compiler launches requested CC or cc; runner selected GCC for explicit C builds but did not export CC to discovery.",
         "classification": "compiler lookup setup errors; no corrected rerun"},
        {"ids": [r["id"] for r in negatives if "template_fixture_is_the_release" in r["id"]],
         "observation": "Template digest checks investigated against immutable integration-base bytes and LF normalization below.",
         "classification": "fixture identity checks remain failed, not waived by normalization"},
        {"ids": [r["id"] for r in negatives if "test_qwen_image_cli" in r["id"]],
         "observation": "Assertion expects processor/tokenizer.json while Windows exception renders backslash separators.",
         "classification": "platform-path mismatch hypothesis; no test weakening"},
        {"ids": [r["id"] for r in negatives if "test_setup_flow" in r["id"]],
         "observation": "Runner forced COLI_VULKAN=0 but stand-in launcher test expects1; four setup-flow teardown errors report Windows log file still in use.",
         "classification": "environment/teardown observations; Job closure subsequently terminates owned descendants, but test errors are not passes"}
    ]
    result = {
        "experiment": summary["experiment"], "source_commit": summary["source_commit"],
        "integration_base": base, "negative_status_events": len(negatives),
        "all_failing_test_sources_byte_identical_to_base": all(s["byte_identical_to_integration_base"] for s in source_checks),
        "source_checks": source_checks, "template_checks": templates, "groups": groups,
        "inference": "Static source/fixture discrimination only. Does not establish that all failures reproduce on baseline, nor prove full-suite correctness.",
        "status_count_warning": "Status events include class-level skips/errors and subtests; do not sum them as unique tests. Standard runner testsRun is recorded separately.",
        "G5": "HOLD; no result relabelled", "retries": 0, "GPU_model_starts": 0,
        "next_minimal_check": "Separately freeze only relevant baseline/fixture confirmations; do not rerun the full suite or performance screen to hide negatives."
    }
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"negative_events": len(negatives),
                      "unchanged_tests": result["all_failing_test_sources_byte_identical_to_base"],
                      "templates": templates}, indent=2))


if __name__ == "__main__":
    main()
