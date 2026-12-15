"""Publish curated CPU regression outcomes, preserving private raw failures."""
import hashlib
import json
from pathlib import Path
import shutil
from run_regression import OUT


def main():
    source = OUT / "regression-cpu.json"
    destination = OUT / "regression-summary.json"
    assert not destination.exists(), "Do not replace evidence"
    raw = json.loads(source.read_text())
    private = Path(raw["private_directory"])
    preserved = private / "regression-cpu-raw.json"
    assert not preserved.exists()
    shutil.copy2(source, preserved)
    data = raw.get("python")
    if data is None and (private / "python-outcomes.json").exists():
        data = json.loads((private / "python-outcomes.json").read_text())
    outcomes = (data or {}).get("outcomes", [])
    # No private stack traces, model paths, server diagnostics or mock secrets.
    curated = [{k: row[k] for k in ("id", "status")} | {
        "private_detail_sha256": hashlib.sha256(row.get("detail", "").encode()).hexdigest()
    } for row in outcomes]
    counts = {status: sum(r["status"] == status for r in outcomes) for status in
              ("pass", "skip", "failure", "error", "subtest_failure", "expected_failure", "unexpected_success")}
    steps = [{k: v for k, v in s.items() if k != "command"} for s in raw["steps"]]
    for s in steps:
        if s["name"].endswith("-build"):
            continue
        if s["name"] != "python-discovery":
            text = (private / s["private_log"]).read_text(errors="replace")
            s["output_tail"] = text[-1400:].replace(str(private), "<private>")
    summary = {
        "experiment": raw["experiment"], "source_commit": raw["source_commit"],
        "plan_sha256": raw["plan_sha256"], "wall_s": raw["wall_s"],
        "completed": raw["completed"], "error": raw.get("error"),
        "steps": steps, "python_counts": counts, "python_tests_run": (data or {}).get("tests_run"),
        "outcomes": curated,
        "raw_receipt_sha256": hashlib.sha256(preserved.read_bytes()).hexdigest(),
        "private_raw_receipt_basename": preserved.name,
        "G5": "HOLD: partial CPU regression, mandatory generated-model/configured full-suite and actual-model API/tool/cancel coverage unresolved",
        "attribution": "Any failures are unqualified observations, not attributed to radix without matched baseline discrimination.",
        "GPU_model_starts": 0, "installed_changes": False, "promoted": False,
        "limits": json.loads((OUT / "regression-plan.json").read_text())["decision"]["unresolved"]
    }
    # Keep the raw receipt private and a no-retry public pointer at its old path.
    source.write_text(json.dumps({
        "experiment": raw["experiment"], "private_raw_receipt_basename": preserved.name,
        "raw_receipt_sha256": summary["raw_receipt_sha256"],
        "summary": destination.name, "no_implicit_retry": True,
        "reason": "Private full tracebacks retained; only curated test statuses published"
    }, indent=2) + "\n")
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Configured CPU regression block", "",
        "**G5 remains HOLD. No model or GPU qualification is implied.**", "",
        f'Source `{raw["source_commit"]}`; private immutable archive; wall {raw["wall_s"]:.2f}s.',
        "Windows kill-on-close jobs bound all owned subprocess trees.",
        "No dependency installation, automatic retry or installed-file change.", "",
        "## Native checks", "",
        "| Step | Exit | Timeout |", "|---|---:|---|"
    ]
    lines += [f'| {s["name"]} | {s["exit_code"]} | {s["timed_out"]} |' for s in steps]
    lines += ["", "## Python discovery", "", json.dumps(counts), "",
              "Individual test IDs/statuses and raw-detail hashes are in `regression-summary.json`.",
              "Full tracebacks/output stay private with content hashes. Missing fixtures/skips",
              "are not passes. Failures need baseline discrimination before any causal attribution.",
              "", "## Outstanding scope", ""]
    lines += ["- " + x for x in summary["limits"]]
    (OUT / "REGRESSION_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: summary[k] for k in
                      ("experiment", "completed", "python_counts", "python_tests_run", "wall_s", "G5")}, indent=2))


if __name__ == "__main__":
    main()
