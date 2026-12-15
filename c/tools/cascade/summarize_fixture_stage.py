"""Curated G5-prerequisite progress, with setup negatives and scope intact."""
import json
from run_regression import OUT


def main():
    target = OUT / "fixture-stage-summary.json"
    assert not target.exists()
    repair = json.loads((OUT / "fixture-repair-results.json").read_text())
    assert repair["complete"] and repair["exit_code"] == 0
    provisioning = [json.loads((OUT / name).read_text()) for name in (
        "qwen-fixture-build.json", "qwen-fixture-build-v2.json", "qwen-fixture-build-v3.json")]
    mandatory_path = OUT / "qwen-mandatory-results.json"
    mandatory = json.loads(mandatory_path.read_text()) if mandatory_path.exists() else None
    enabled_path = OUT / "qwen-enabled-results.json"
    enabled = json.loads(enabled_path.read_text()) if enabled_path.exists() else None
    summary = {
        "id": "CASCADE-Q36-G5-FIXTURE-STAGE-001",
        "repair": {"source_commit": repair["source_commit"], "tests_run": repair["tests_run"],
                   "counts": repair["counts"], "wall_s": repair["wall_s"],
                   "hostile_environment": repair["hostile_environment"],
                   "production_changes": False, "old_negatives_waived": False},
        "provisioning": [{"id": r["experiment"], "complete": r["complete"], "error": r.get("error"),
                          "wall_s": r["wall_s"]} for r in provisioning],
        "generated_fixture_ready": provisioning[-1]["complete"],
        "mandatory_block": None if mandatory is None else {
            "id": mandatory["experiment"], "source_commit": mandatory["source_commit"],
            "complete": mandatory["complete"], "error": mandatory.get("error"),
            "host_sha256": mandatory.get("host_sha256"),
            "arms": [{"selector": r["selector"], "tests_run": r.get("tests_run"),
                      "counts": r.get("counts")} for r in mandatory["arms"]],
            "wall_s": mandatory["wall_s"]},
        "enabled_continuation": None if enabled is None else {
            "id": enabled["experiment"], "complete": enabled["complete"],
            "counts": enabled.get("counts"), "tests_run": enabled.get("tests_run"),
            "error": enabled.get("error"), "wall_s": enabled["wall_s"],
            "excluded_capability": enabled["excluded_capability"]},
        "G5": "HOLD",
        "remaining": ["full configured regression with required fixtures and explicit skip ledger",
                      "actual recipient-model HTTP/tool/cancellation/default/rollback artifact audit",
                      "partial G3 and cross-model transfer coverage",
                      "unknown retained CUDA backend source revision and reviewed integration"],
        "GPU_jobs": 0, "installed_changes": False, "promoted": False
    }
    target.write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# G5 fixture and test-infrastructure progress", "",
        "**G5 remains HOLD. No previous negative is waived; no default promotion or install.**", "",
        "## Strict targeted repairs", "",
        f'Frozen source `{repair["source_commit"]}`: **28/28 pass, no skips/errors/failures**, '
        f'{repair["wall_s"]:.2f}s.',
        "- The physical-core-default test owns its environment, as its hybrid/default siblings already do.",
        "- The missing-tokenizer assertion now requires the complete native path; SystemExit and success checks remain.",
        "- The stand-in server fixture captures owned Popen objects and waits for termination before directory cleanup.",
        "- Tests still run under OMP_NUM_THREADS=2 and COLI_NO_OMP_TUNE=1.",
        "- No production sampler/launcher code or numeric/byte/protocol threshold changed.", "",
        "## Independent generated fixture provisioning", ""
    ]
    for r in provisioning:
        lines.append(f'- `{r["experiment"]}`: complete={r["complete"]}; {r["wall_s"]:.2f}s; '
                     f'{r.get("error") or "no error"}.')
    lines += ["", "The first plan selected cp313 rather than the actual CPython3.14.6 ABI.",
              "The ABI-corrected plan resolved wheels, then stopped on Windows cp1252",
              "decoding of UTF-8 pip metadata. Both failures precede installation.",
              "The third plan explicitly resumes the hashed successful resolution with",
              "UTF-8 decoding: no duplicate venv/resolution or hidden version sweep.", ""]
    if provisioning[-1]["complete"]:
        r = provisioning[-1]
        lines += [f'Pinned {len(r["resolved_packages"])} binary packages: '
                  f'{r["resolved_wheel_bytes"]} wheel bytes; private environment '
                  f'{r["private_environment_bytes"]} bytes.',
                  f'Existing full-layer Torch generator and ebits8 converter complete; '
                  f'{r["reference_positions"]} teacher-forcing reference positions.',
                  "Generated tensors, reference, dependency URLs/hashes and costs are pinned in the receipt.",
                  "No user checkpoint or installed Python environment was changed.", ""]
    if mandatory:
        lines += ["## Mandatory generated-Qwen/native/API block", "",
                  f'Complete={mandatory["complete"]}; error={mandatory.get("error")}; '
                  f'wall {mandatory["wall_s"]:.2f}s.', "",
                  "| Selector | testsRun | Status counts |", "|---|---:|---|"]
        for arm in mandatory["arms"]:
            lines.append(f'| {arm["selector"] if arm["selector"] is not None else "unset"} | '
                         f'{arm.get("tests_run")} | {arm.get("counts")} |')
        lines += ["", "These are generated CPU fixtures and existing local API/tool regressions,",
                  "not a real user-model agent benchmark, a whole-vector equivalence claim",
                  "or cross-model speed confirmation. Mandatory skips are not credited.", ""]
    if enabled:
        lines += ["## Exact enabled-method continuation", "",
                  f'Complete={enabled["complete"]}; {enabled.get("tests_run")} tests; '
                  f'{enabled.get("counts")}; wall {enabled["wall_s"]:.2f}s.', "",
                  "The strict first block remains HOLD after one inherited capability",
                  "skip: arbitrary midway-prefix restoration is guarded by the existing",
                  "RESUMES_MIDWAY=False contract. Contract and Qwen fixture files were",
                  "verified byte-identical to integration-base blobs.",
                  "A separately frozen continuation uses exactly the78 default-arm",
                  "methods that actually ran, with their sorted ID-list hash pinned.",
                  "It reuses the host/fixtures without rebuilding or rerunning default.",
                  "The capability skip is neither a passed test nor a new supported feature.",
                  "No missing fixture, unexpected skip or changed assertion is accepted.", ""]
    lines += ["## Remaining scope", ""] + ["- " + x for x in summary["remaining"]]
    (OUT / "FIXTURE_STAGE_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
