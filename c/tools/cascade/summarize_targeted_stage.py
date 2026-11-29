"""Publish targeted fixture resolution without closing non-reproduced full-suite failures."""
import json
from run_regression import OUT


def main():
    target = OUT / "targeted-stage-summary.json"
    assert not target.exists()
    probe = json.loads((OUT / "targeted-discrimination-results.json").read_text())
    binding = json.loads((OUT / "prefix-fixture-binding-results.json").read_text())
    old = json.loads((OUT / "C-cache-preflight.json").read_text())
    admission = json.loads((OUT / "C-cache-preflight-v2.json").read_text())
    assert probe["complete"] and binding["complete"] and admission["complete"]
    summary = {
        "id": "CASCADE-Q36-G5-TARGETED-STAGE-001",
        "unmodified_prefix_store": {"source_commit": probe["source_commit"], "tests": 6,
                                   "all_pass": all(r["status"] == "pass" for r in probe["prefix_outcomes"]),
                                   "host_sha256": probe["host_sha256"], "wall_s": probe["wall_s"]},
        "fixture_binding": {"source_commit": binding["source_commit"], "tests": binding["tests_run"],
                            "all_pass": all(r["status"] == "pass" for r in binding["outcomes"]),
                            "original128_preserved": binding["original128_preserved"], "wall_s": binding["wall_s"]},
        "source_controls": probe["source_controls"],
        "OLMOE_rule_identical_to_base": probe["OLMOE_rule_identical_to_base"],
        "focused_probes": [{"condition": r["condition"], "OLMOE_command_found": r["olmoe_target_found"],
                            "Vulkan_preprocessing_succeeded": r["preprocessing_succeeded"]}
                           for r in probe["probes"]],
        "interpretation": "320 fixture resolves the six native prefix-store errors under the unchanged contract; dedicated routing keeps128 and320 workload geometries separate. Focused Make/Vulkan probes succeed in both environments but do not reproduce or close the original all-target/flavour/full-suite failures.",
        "C_admission": {"original_preflight_complete": old["complete"],
                        "v2_preflight_complete": admission["complete"],
                        "native_sources_verified": admission["native_source_files_verified"],
                        "sealed_cached_entries": admission["sealed_cache_verified"],
                        "configured_raw_entries": admission["configured_entries"],
                        "configured_unique_entries": admission["configured_unique_entries"],
                        "duplicate_aliases": admission["duplicate_aliases"],
                        "allowed_planned_refresh": admission["sealed_entries_planned_for_rebuild"],
                        "historical_compiler_byte_identity": "not retrospectively reconstructed; current compiler hash and prior path/version are explicit"},
        "G5": "HOLD",
        "remaining": ["Evaluate separately frozen C continuation; admission is not execution/pass",
                      "Original full-suite Make/Vulkan inspection negatives remain unresolved despite focused non-reproduction",
                      "Fresh configured Python regression must bind prefix320 separately from mandatory128 fixture",
                      "Actual-recipient HTTP/tool/cancel/default/rollback audit remains disabled pending evaluation/release",
                      "Partial G3, other-model transfer, unknown CUDA binary source revision and reviewed integration remain open"],
        "GPU_jobs": 0, "old_negatives_waived": False, "promoted": False
    }
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Targeted prefix-fixture and Make/Vulkan discrimination", "",
        "**G5 remains HOLD; no original failed test or admission is relabelled.**", "",
        "## Prefix-store geometry and routing", "",
        f'Unchanged, integration-base-identical prefix-store test:6/6 pass using a',
        f'separately generated320-token fixture; process block {probe["wall_s"]:.2f}s.',
        "The same pinned CPU host is reused; no package/host rebuild, runtime or",
        "cache-policy change. Existing cold-read byte/logit assertions stay intact.",
        "This is generated-fixture correctness, not a full-vector or recipient-speed claim.", "",
        f'Dedicated `QWEN36_PREFIX_STORE_TINY` routing:9/9 pass in {binding["wall_s"]:.2f}s,',
        "including metadata/precedence tests with the global setting still pointing",
        "to128 and a fail-closed320-vocabulary check before native startup.",
        "The original128 fixture hashes are preserved. No tests are skipped.", "",
        "## Focused Make/Vulkan observations", "",
        "The focused OLMOE target command is found and colibri VK=1 preprocessing",
        "succeeds in both sanitized and explicit-native OS/shell environments.",
        "The inspected test files, OLMOE rule and colibri.c match integration base.",
        "**This is focused non-reproduction, not a pass for the original all-target/",
        "flavour/full-suite checks and not a runtime Vulkan/GPU test.**", "",
        "## C-cache admission (not execution)", "",
        f'{admission["native_source_files_verified"]} native sources and '
        f'{admission["sealed_cache_verified"]} sealed binary/depfile entries verified.',
        "The original admission correctly rejects one planned cached refresh.",
        "A read-only Make debug trace explains `.build-config` invalidating",
        "`tests/segment_runtime_nocuda.o`, then the OLMOE lifecycle test.",
        "V2 allows only that refresh with pre-refresh byte preservation; the other",
        "134 sealed binaries must remain unchanged. No forced timestamp or -B rebuild.",
        f'Raw inventory:{admission["configured_entries"]} entries; '
        f'{admission["configured_unique_entries"]} unique binary paths. Duplicate aliases',
        "remain recorded but are not extra executions, tests or independent replicates.",
        "Current compiler bytes are sealed; historical compiler bytes are not invented.", "",
        "## Remaining", ""
    ]
    lines += ["- " + x for x in summary["remaining"]]
    (OUT / "TARGETED_STAGE_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
