"""Publish full configured regression scope without converting skips to passes."""
import json
from run_regression import OUT


def main():
    target = OUT / "full-regression-summary.json"
    assert not target.exists()
    result = json.loads((OUT / "full-regression-results.json").read_text())
    preflight = json.loads((OUT / "full-regression-preflight-v2.json").read_text())
    old = json.loads((OUT / "full-regression-preflight.json").read_text())
    c_rows = result["C_tests"]
    p_rows = result.get("python_outcomes", [])
    skip_classes = {}
    for row in p_rows:
        if row["status"] == "skip":
            key = row["skip_classification"]
            skip_classes[key] = skip_classes.get(key, 0) + 1
    summary = {
        "id": result["experiment"], "source_commit": result["source_commit"],
        "complete": result["complete"], "configured_successful": result.get("configured_successful", False),
        "error": result.get("error"),
        "C_inventory": len(result["C_inventory"]),
        "C_build_complete": result.get("C_build_complete", False),
        "C_executed": len(c_rows),
        "C_status_counts": {status: sum(r["status"] == status for r in c_rows) for status in
                            ("pass", "failed", "zero_exit_with_skip_text_not_full_pass_credit")},
        "C_execution_complete": result.get("C_execution_complete", False),
        "Python_native_prerequisites_complete": result.get("python_native_prerequisites_complete", False),
        "Python_discovery_complete": result.get("python_discovery_complete", False),
        "Python_tests_run": result.get("python_tests_run"),
        "Python_status_counts": result.get("python_counts"),
        "Python_skip_classes": skip_classes,
        "mandatory_methods_not_passed": result.get("mandatory_methods_not_passed"),
        "negative_python_events": [{k: r[k] for k in ("id", "status", "private_detail_sha256")}
                                   for r in p_rows if r["status"] in
                                   ("failure", "error", "subtest_failure", "unexpected_success")],
        "cost": {"wall_s": result["wall_s"], "failed_preflight_s": old["wall_s"],
                 "corrected_preflight_s": preflight["wall_s"], "GPU_jobs": 0},
        "G5": "HOLD: actual-recipient HTTP/tools/cancel/default-selector/rollback audit and any configured failures/gaps remain unresolved",
        "remaining": [
            "Every failed/unbuilt/skipped configuration remains explicit; no suite-completion or source-causation inference from process exit alone",
            "Optional missing dependency/fixture/backend skips are not executed proof",
            "Actual-recipient HTTP/tool/cancellation and artifact/default-selector/rollback qualification not launched by this CPU plan",
            "Partial G3, other-model transfer, unknown CUDA backend source revision and reviewed integration remain open"
        ],
        "promoted": False, "installed_changes": False, "old_negatives_waived": False
    }
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Fresh full configured Windows CPU regression", "",
        "**G5 remains HOLD; no historical negative or skip is waived.**", "",
        f'Source `{result["source_commit"]}`; canonical archive, pinned generated Qwen fixtures,',
        "explicit GCC/Make/shell/Windows platform, DORY_CPU_SAMPLE_RADIX=1.",
        "The original sanitized-OS dry-run failure is preserved; corrected admission",
        f'keeps all {summary["C_inventory"]} configured native test entries.', "",
        "## Native suite", "",
        f'Build complete: {summary["C_build_complete"]}. Executed '
        f'{summary["C_executed"]}/{summary["C_inventory"]}; execution complete: {summary["C_execution_complete"]}.',
        f'Status counts: {summary["C_status_counts"]}.',
        "Zero exit with skip text is recorded separately, not full passed coverage.", "",
        "## Python suite", "",
        f'Native prerequisites complete: {summary["Python_native_prerequisites_complete"]}.',
        f'Discovery complete: {summary["Python_discovery_complete"]}; testsRun={summary["Python_tests_run"]}.',
        f'Status events: {summary["Python_status_counts"]}.',
        f'Skip classes: {skip_classes}.',
        f'Required78 methods not passed: {summary["mandatory_methods_not_passed"]}.',
        "Class-level status events and failed subtests are not additive unique-test counts.", "",
        "## Negative events", ""
    ]
    lines += [f'- `{r["id"]}`: {r["status"]}' for r in summary["negative_python_events"]]
    lines += ["", "Private logs/tracebacks remain content-hashed; full per-test/skip ledger is in",
              "`full-regression-results.json`. No automatic retries or baseline attribution.",
              "", "## Remaining scope", ""] + ["- " + x for x in summary["remaining"]]
    lines += ["", f'Campaign wall: {result["wall_s"]:.2f}s; GPU jobs0. Installed runtime/models unchanged.']
    (OUT / "FULL_REGRESSION_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
