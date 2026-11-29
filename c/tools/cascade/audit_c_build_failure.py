"""Read-only linker/source/cache audit after the stopped C continuation."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
from run_regression import ROOT, OUT

BASE = "ab98f29f8acef3a48dc37838c3d896c9acc9b908"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    target = OUT / "C-continuation-build-failure-audit.json"
    assert not target.exists()
    result_path = OUT / "C-cache-continuation-results-v2.json"
    result = json.loads(result_path.read_text())
    assert not result["complete"] and result["C_tests"] == []
    private = Path(result["private_directory"])
    c = private / "c"
    log = private / "continue-C-v2-remaining-build.log"
    text = log.read_text(encoding="utf-8", errors="replace")
    symbols = sorted(set(re.findall(r"undefined reference to [`']([^']+)'", text)))
    assert symbols and "coli_v4_layer_gpu" in symbols
    folded = re.sub(r"\\\r?\n[ \t]*", " ", text)
    command = next(shlex.split(line) for line in folded.splitlines()
                   if "-o tests/test_deepseek_v4.exe " in line)
    linked = [w for w in command if w.endswith(".o")]
    lines = (c / "deepseek_v4.c").read_text(encoding="utf-8").splitlines()
    # Named definitions below are source-reviewed, not inferred from reference/call sites.
    definitions = {
        "coli_v4_layer_gpu": ("void *coli_v4_layer_gpu(", "COLI_V4_UNIT_LAYER_RESIDENT"),
        "coli_v4_head_cache_load": ("int coli_v4_head_cache_load(", "COLI_V4_UNIT_HEAD_CACHE"),
        "coli_v4_hybrid_enabled": ("int coli_v4_hybrid_enabled(", "COLI_V4_UNIT_EXPERT_STORE_AUTO"),
        "coli_v4_hot_split_on": ("int coli_v4_hot_split_on(", "COLI_V4_UNIT_EXPERT_STORE_AUTO"),
        "coli_v4_gpu_resident_first": ("int coli_v4_gpu_resident_first(", "COLI_V4_UNIT_EXPERT_STORE_AUTO")
    }
    providers = []
    for symbol in symbols:
        if symbol not in definitions:
            continue
        prefix, unit = definitions[symbol]
        line = next(i + 1 for i, s in enumerate(lines) if s.startswith(prefix))
        providers.append({"symbol": symbol, "definition_line": line, "guarded_unit": unit,
                          "provider_in_link_command": unit + ".o" in linked,
                          "provider_object_available": (c / (unit + ".o")).exists()})
    sources = []
    for name in ("deepseek_v4.c", "Makefile.deepseek-v4", "Makefile.deepseek-v4.units"):
        blob = subprocess.check_output(["git", "show", BASE + ":c/" + name], cwd=ROOT)
        sources.append({"path": "c/" + name, "byte_identical_to_integration_base": (c / name).read_bytes() == blob,
                        "sha256": digest(c / name)})
    base_make = subprocess.check_output(["git", "show", BASE + ":c/Makefile"], cwd=ROOT).decode()
    def link_block(source):
        return source.split("V4_HOT_TEST_OBJ =", 1)[1].split("# Real-DLL gate", 1)[0]
    same_rule = link_block((c / "Makefile").read_text()) == link_block(base_make)
    cache = json.loads((OUT / "full-regression-cache-inventory.json").read_text())
    changes = []
    for row in cache["artifacts"]:
        if row["available"]:
            current = digest(c / row["binary"]) if (c / row["binary"]).exists() else None
            if current != row["sha256"]:
                changes.append({"binary": row["binary"], "before_sha256": row["sha256"],
                                "after_sha256": current})
    saved = [{"path": row["path"],
              "backup_matches": digest(private / row["saved_relative_path"]) == row["before_sha256"]}
             for row in result["preserved_prior_artifacts"]]
    unique = list(dict.fromkeys(row["binary"] for row in cache["artifacts"]))
    available = [name for name in unique if (c / name).is_file()]
    receipt = {
        "id": "CASCADE-Q36-C-LINK-FAILURE-AUDIT-001",
        "result_sha256": digest(result_path), "private_log_sha256": digest(log),
        "link_target": "tests/test_deepseek_v4.exe", "undefined_symbols": symbols,
        "linked_objects": linked, "source_provider_map": providers,
        "configuration_scope": "Captured Windows regression with LTO=0; no claim that default/other-LTO baseline links fail",
        "source_identity": sources, "V4_test_link_block_identical_to_integration_base": same_rule,
        "inference": "The five source-mapped undefined functions have guarded provider units absent from the actual link command; remaining undefined names are not mapped here. Source and link-block identity support a pre-existing wiring hypothesis, but no matched baseline link or proposed repair is executed here.",
        "sealed_cache_changes_after_failure": changes,
        "only_approved_cached_binary_changed": all(
            r["binary"] == "tests/test_olmoe_segment_lifecycle.exe" for r in changes),
        "preserved_prior_artifacts": saved,
        "post_failure_available_unique_entries": len(available),
        "post_failure_missing_unique_entries": [name for name in unique if name not in available],
        "availability_is_passed_credit": False,
        "native_test_executions": 0, "new_builds_or_retries": 0, "GPU_jobs": 0,
        "G5": "HOLD; no C execution phase or actual-recipient audit"
    }
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("undefined_symbols", "source_provider_map", "V4_test_link_block_identical_to_integration_base",
                       "only_approved_cached_binary_changed", "preserved_prior_artifacts",
                       "post_failure_available_unique_entries", "post_failure_missing_unique_entries", "G5")}, indent=2))


if __name__ == "__main__":
    main()
