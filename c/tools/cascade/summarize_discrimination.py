"""Compare frozen failure-only cells without replacing original regression results."""
import json
from pathlib import Path
from run_regression import OUT


def signatures(rows, negative_only=False):
    return sorted((r["id"].replace("tests.", ""), r["status"]) for r in rows
                  if not negative_only or r["status"] in ("failure", "error", "subtest_failure"))


def main():
    destination = OUT / "discrimination-summary.json"
    assert not destination.exists()
    raw = json.loads((OUT / "discrimination-results.json").read_text())
    prior = json.loads((OUT / "regression-summary.json").read_text())
    assert raw["complete"] and len(raw["cells"]) == 3
    original, retained, baseline = raw["cells"]
    assert all(c["owned_job_closed"] and not c["timed_out"] for c in raw["cells"])
    prior_negative = signatures(prior["outcomes"], True)
    observed_negative = signatures(original["outcomes"], True)
    prior_set, observed_set = set(prior_negative), set(observed_negative)
    pair_matches = signatures(retained["outcomes"]) == signatures(baseline["outcomes"])
    result = {
        "experiment": raw["experiment"], "plan_sha256": raw["plan_sha256"],
        "original_baseline_reproduced_all_prior_negative_ids": prior_set <= observed_set,
        "prior_negative_events": len(prior_negative),
        "baseline_original_negative_events": len(observed_negative),
        "prior_negatives_not_reproduced": sorted(prior_set - observed_set),
        "baseline_original_new_negatives": sorted(observed_set - prior_set),
        "corrected_pair_identical_test_status_signatures": pair_matches,
        "cells": [{k: c[k] for k in ("source", "configuration", "source_commit",
                                    "tests_run", "counts", "exit_code", "wall_s")}
                  for c in raw["cells"]],
        "corrected_retained_negatives": signatures(retained["outcomes"], True),
        "corrected_baseline_negatives": signatures(baseline["outcomes"], True),
        "interpretation": "All original negative IDs reproduce without radix, but corrected cells are not fully concordant; platform/environment/teardown gaps remain. No full regression claim or old failure-to-pass relabelling is justified.",
        "limits": [
            "Corrected snapshot/environment is a different configuration, not a timing replicate",
            "Tests are boundary/fixture checks, not forward-state or actual-model API/tool/cancel qualification",
            "No assertion, production source or expected hash changed",
            "Any unmatched negative remains unresolved; no automatic retry",
            "Required generated Qwen oracle/seed/dump and full configured suite remain pending"
        ],
        "cost": {"wall_s": raw["wall_s"], "cells": 3, "GPU_model_starts": 0},
        "G5": "HOLD", "promoted": False, "installed_changes": False
    }
    destination.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# Failure-only matched baseline discrimination", "",
        "**G5 remains HOLD. Original regression negatives are unchanged.**", "",
        "Frozen plan: `discrimination-plan.json`; no full-suite or performance rerun.",
        "Original baseline bytes match the prior snapshot hashes. Corrected snapshots",
        "match raw Git blobs, including the release template byte-digest fixtures.", "",
        "| Source | Configuration | testsRun | Pass events | Failures | Errors | Failed subtests |",
        "|---|---|---:|---:|---:|---:|---:|"
    ]
    for cell in result["cells"]:
        counts = cell["counts"]
        lines.append(f'| {cell["source"]} | {cell["configuration"]} | {cell["tests_run"]} | '
                     f'{counts["pass"]} | {counts["failure"]} | {counts["error"]} | {counts["subtest_failure"]} |')
    lines += ["", f'All prior negative IDs reproduced on original baseline: '
              f'{result["original_baseline_reproduced_all_prior_negative_ids"]}.',
              f'Corrected baseline/retained status signatures agree: {pair_matches}.', "",
              result["interpretation"], "",
              "## Remaining corrected-retained negatives", ""]
    lines += [f"- `{name}`: {status}" for name, status in result["corrected_retained_negatives"]]
    if not result["corrected_retained_negatives"]:
        lines.append("- None in this selected scope.")
    lines += ["", "## Limits", ""] + ["- " + x for x in result["limits"]]
    lines += ["", f'Total cost {raw["wall_s"]:.2f}s, three CPU cells, zero GPU/model starts.',
              "Private logs/tracebacks remain content-hashed in `discrimination-results.json`."]
    (OUT / "DISCRIMINATION_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
