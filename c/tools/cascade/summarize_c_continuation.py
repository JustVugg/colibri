"""Native continuation outcome, preserving earlier unsuccessful full-suite scope."""
import json
from run_regression import OUT


def main():
    target = OUT / "C-continuation-summary.json"
    assert not target.exists()
    result = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
    rows = result["C_tests"]
    summary = {
        "id": result["experiment"], "source_commit": result["source_commit"],
        "driver_commit": result.get("driver_commit"),
        "complete": result["complete"], "error": result.get("error"),
        "C_build_complete": result.get("C_build_complete", False),
        "configured_raw_entries": result.get("configured_entries"),
        "configured_unique_entries": result.get("configured_unique_entries"),
        "duplicate_aliases": result.get("duplicate_aliases", {}),
        "unique_entries_executed": len(rows),
        "status_counts": {s: sum(r["status"] == s for r in rows) for s in
                          ("pass", "failed", "zero_exit_with_skip_text_not_full_pass_credit")},
        "negative_native_events": [{k: r[k] for k in ("binary", "exit_code", "timed_out", "log_sha256")}
                                   for r in rows if r["status"] == "failed"],
        "skip_native_events": [{k: r[k] for k in ("binary", "skip_text", "log_sha256")}
                               for r in rows if r["skip_text"]],
        "sealed_cache_verified": result.get("sealed_cache_verified"),
        "native_sources_verified": result.get("native_source_files_verified"),
        "preserved_prior_artifacts": result.get("preserved_prior_artifacts", []),
        "refreshed_artifacts": result.get("refreshed_artifacts", []),
        "other_cached_entries_preserved": result.get("unrefreshed_sealed_entries_preserved"),
        "wall_s": result["wall_s"], "GPU_jobs": 0,
        "G5": "HOLD: evaluate native negatives/skips plus unresolved original Python inspection and actual-recipient HTTP/tool/cancel/default/rollback scope",
        "old_full_suite_receipt_waived": False, "promoted": False,
        "remaining": [
            "Native success applies to the exact source/build/artifact scope, not missing dependencies/backends",
            "Duplicate aliases are not extra tests/independent replicates; zero exit with skip text is not full passed coverage",
            "Original Python Make/Vulkan negatives remain unresolved despite focused non-reproduction",
            "Actual-recipient audit remains disabled until remaining evidence is evaluated and separately released",
            "Partial G3, other-model transfer, unknown CUDA backend source revision and reviewed integration remain open"
        ]
    }
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Identity-gated C-cache continuation", "",
        "**G5 remains HOLD; no earlier unsuccessful receipt is waived.**", "",
        f'Native source `{summary["source_commit"]}`, driver `{summary["driver_commit"]}`.',
        f'Complete={summary["complete"]}; build complete={summary["C_build_complete"]}; error={summary["error"]}.',
        f'Inventory:{summary["configured_raw_entries"]} raw / {summary["configured_unique_entries"]} unique entries.',
        f'Executed:{len(rows)} unique paths; statuses:{summary["status_counts"]}.',
        f'Duplicate aliases:{summary["duplicate_aliases"]}.', "",
        f'Verified cache:{summary["sealed_cache_verified"]}; native files:{summary["native_sources_verified"]}.',
        "Only the explained OLMOE shared-object/test refresh was allowed, with",
        "pre-refresh bytes/hashes preserved. No blanket -B or timestamp manipulation.",
        f'Other sealed binaries unchanged:{summary["other_cached_entries_preserved"]}.', "",
        "## Native failures", ""
    ]
    lines += [f'- `{r["binary"]}`: exit={r["exit_code"]}, timeout={r["timed_out"]}'
              for r in summary["negative_native_events"]]
    lines += ["", "## Remaining", ""] + ["- " + s for s in summary["remaining"]]
    lines += ["", f'Continuation wall {result["wall_s"]:.2f}s, zero GPU jobs.',
              "Full per-binary logs/hashes/skip text are indexed in `C-cache-continuation-results-v2.json`.",
              "Do not add these functional-regression timings to inference speedups."]
    (OUT / "C_CONTINUATION_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
