"""Recompute held-out private log/memory receipts, including rejected attempts."""
import hashlib
import json
from pathlib import Path
import re
from run_serving import OUT, atomic, fingerprint


def main():
    build = json.loads((OUT / "serving-build.json").read_text())
    root = Path(build["private_directory"])
    report = {"experiment": "CASCADE-Q36-G3-001", "runs": [],
              "scope": "Private captured stderr/memory receipts, not physical GPU exclusion or exact instantaneous VRAM",
              "passed": True}
    for phase in ("screen", "profile"):
        data = json.loads((OUT / f"heldout-{phase}.json").read_text())
        for run in data["runs"]:
            text = (root / run["private_log_basename"]).read_text(encoding="utf-8")
            text = text[:-1] if text.endswith("\n") else text
            series = root / run["private_memory_series_basename"]
            samples = json.loads(series.read_text())["samples"]
            checks = {
                "log_hash": hashlib.sha256(text.encode()).hexdigest() == run["private_log_sha256"],
                "memory_hash": fingerprint(series) == run["private_memory_series_sha256"],
                "chain_activated": bool(re.search(r"\[chain\] qwen36: 32 layers on CUDA device", text)),
                "sample_count": len(samples) == run["memory"]["samples"],
                "working_set_peak": max(s["peak_rss"] for s in samples) == run["memory"]["engine_peak_working_set_bytes"],
                "private_peak": max(s["private"] for s in samples) == run["memory"]["engine_sampled_peak_private_bytes"],
                "device_sample_peak": max(s["gpu_used"] for s in samples) == run["memory"]["total_device_sampled_peak_used_bytes"],
                "owned_cleanup": run["owned_process_exited"] and run["exit_code"] == 0,
                "no_runtime_fallback": run["fallback_errors"] == 0}
            for name, module in run["loaded_modules"].items():
                checks[name + "_identity"] = module["sha256"] == build["artifacts"][name]["sha256"]
            item = {"phase": phase, "block": run["block"], "repeat": run["repeat"],
                    "radix": run["radix"], "measured_requests": len(run["requests"]),
                    "checks": checks, "passed": all(checks.values())}
            report["runs"].append(item)
            report["passed"] &= item["passed"]
    atomic(OUT / "heldout-runtime-audit.json", report)
    print(json.dumps({"passed": report["passed"], "runs": len(report["runs"])}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
