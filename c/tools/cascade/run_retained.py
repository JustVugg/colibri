"""Bounded retained host x existing prefix-reuse qualification; no installation."""
import hashlib
import json
import os
from pathlib import Path
import re
import time
from run_serving import OUT, Engine, atomic, fingerprint, validate_environment
from token_preflight import check_budgets


def same_output(a, b):
    for key in ("output_sha256", "prompt_tokens", "generated_tokens", "limit_reached"):
        if a[key] != b[key]:
            raise RuntimeError(f"retained/prototype/cell output mismatch: {key}")


def main():
    destination = OUT / "retained-native.json"
    if destination.exists():
        raise RuntimeError("Refusing to overwrite retained-path evidence or implicitly retry")
    plan = json.loads((OUT / "retained-plan.json").read_text())
    build = json.loads((OUT / "retained-build.json").read_text())
    authority = json.loads((OUT / "autonomous-approval.json").read_text())
    assert plan["approval"] == authority["id"] and build["complete"]
    assert len(build["runs"]) == 6
    exe = Path(build["private_directory"]) / "c/retained.exe"
    for name, item in build["artifacts"].items():
        assert fingerprint(exe.parent / name) == item["sha256"]
    prompt = json.loads((OUT / "heldout-prompts.json").read_text())["heldout_mid"]
    warmup = json.loads((OUT / "serving-prompts.json").read_text())["short"]
    model = Path(os.environ["LOCALAPPDATA"]) / "Colibri/models/qwen35-9b-q6"
    preflight = check_budgets({"warmup": warmup, "prompt": prompt}, model / "tokenizer.json")
    assert preflight["fits_all"] and preflight["prompts"]["prompt"]["native_prompt_tokens"] == 263
    reference = json.loads((OUT / "heldout-screen.json").read_text())
    prototype = next(r for r in reference["runs"] if r["block"] == "heldout_mid" and r["radix"] == 0)
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(plan["environment"])
    env["SNAP"] = str(model)
    validate_environment(env)  # Fixed fields match the earlier prefix-off experiment.
    begin = time.perf_counter()
    report = {"experiment": plan["id"], "source_commit": build["source_commit"],
              "plan_sha256": fingerprint(OUT / "retained-plan.json"),
              "runner_sha256": fingerprint(Path(__file__)),
              "artifacts": build["artifacts"], "native_preflight": preflight,
              "scope": "Uninstrumented retained sampler x existing native prefix path; not full G5",
              "cells": [], "contrasts": [], "complete": False, "promoted": False,
              "model_rng_limit": "Exact rank/RNG-state oracles use this retained header/config; model trajectory checks use output hashes/counts/stops, not an injected model RNG probe",
              "isolation": "single experimental family; ambient desktop preserved, not physically excluded"}
    ledger = {"experiment": plan["id"], "maximum_starts": 4, "attempts": []}
    try:
        for index, cell in enumerate(plan["cells"]):
            if time.perf_counter() - begin >= 600:
                raise TimeoutError("retained-path wall budget")
            selector = None if index == 0 else str(cell["radix"])
            child_env = dict(env, COLI_KV_PREFIX=str(cell["prefix"]))
            if selector is not None:
                child_env["DORY_CPU_SAMPLE_RADIX"] = selector
            # The first cell deliberately leaves the selector absent (actual default).
            ledger["attempts"].append({**cell, "selector": selector})
            assert len(ledger["attempts"]) <= 4
            atomic(OUT / "retained-start-ledger.json", ledger)
            run = {**cell, "selector": selector, "requests": [], "complete": False}
            report["cells"].append(run)
            atomic(destination, report)
            engine = None
            try:
                engine = Engine(exe, child_env, timeout_s=min(180, 600-(time.perf_counter()-begin)),
                                expect_diagnostics=False)
                run["pid"] = engine.proc.pid
                run["load_s"] = engine.load_s
                run["loaded_modules"] = engine.modules
                for name, module in engine.modules.items():
                    assert Path(module["path"]).parent == exe.parent
                    assert module["sha256"] == build["artifacts"][name]["sha256"]
                run["warmup"] = engine.ask("warmup", warmup, 8, 0.)
                assert any("[chain] qwen36: 32 layers on CUDA device" in s for s in engine.logs)
                for name, temp in (("greedy", 0.), ("sampled", .7)):
                    at = len(engine.logs)
                    request = engine.ask(name, prompt, 32, temp)
                    assert request["prompt_tokens"] == 263 and request["generated_tokens"] >= 8
                    assert request["diagnostic"] is None, "retained binary unexpectedly instrumented"
                    request["prefix_messages"] = [s for s in engine.logs[at:] if s.startswith("[PREFIX]")]
                    run["requests"].append(request)
                for actual, expected in zip(run["requests"], prototype["requests"]):
                    same_output(actual, expected)
                sampled_logs = "\n".join(run["requests"][1]["prefix_messages"])
                reached = bool(re.search(r"(?:reusing 263 of 263|snapshot: 263 of 263)", sampled_logs))
                run["sampled_prefix_reuse_reached"] = reached
                assert reached == bool(cell["prefix"]), "prefix interaction path did not execute as planned"
                run["complete"] = True
            finally:
                if engine:
                    engine.close()
                    run["exit_code"] = engine.proc.returncode
                    run["owned_process_exited"] = engine.proc.poll() is not None
                    assert run["owned_process_exited"] and run["exit_code"] == 0
                    run["memory"] = engine.observer.summary()
                    lines = [s for s in engine.logs if s.startswith("DORY_CPU_SAMPLE_RADIX ")]
                    assert len(lines) == 1
                    expected = "(unset)" if selector is None else "= " + selector
                    assert lines[0].endswith(expected), "selector not observed in actual native environment dump"
                    run["selector_environment_observation"] = lines[0]
                    run["runtime_fallback_errors"] = sum(bool(re.search(
                        r"chain stays off|per-matrix path|device was lost|rebuilding.*CPU|CUDA error|-- stopping",
                        s, re.I)) for s in engine.logs)
                    assert run["runtime_fallback_errors"] == 0
                    raw = "\n".join(engine.logs)
                    log = exe.parent.parent / f"retained-{cell['prefix']}-{cell['radix']}.log"
                    log.write_text(raw + "\n", encoding="utf-8")
                    run["private_log_basename"] = log.name
                    run["private_log_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
                    memory = exe.parent.parent / f"retained-{cell['prefix']}-{cell['radix']}-memory.json"
                    atomic(memory, {"samples": engine.observer.samples})
                    run["private_memory_basename"] = memory.name
                    run["private_memory_sha256"] = fingerprint(memory)
            atomic(destination, report)
        for prefix in (0, 1):
            off = next(r for r in report["cells"] if r["prefix"] == prefix and r["radix"] == 0)
            on = next(r for r in report["cells"] if r["prefix"] == prefix and r["radix"] == 1)
            for a, b in zip(off["requests"], on["requests"]):
                same_output(a, b)
            report["contrasts"].append({"prefix": prefix, "exact_outputs": True,
                "sampled_request_rate_change_pct": 100*(off["requests"][1]["wall_s"]/on["requests"][1]["wall_s"]-1),
                "greedy_control_change_pct": 100*(off["requests"][0]["wall_s"]/on["requests"][0]["wall_s"]-1)})
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["wall_s"] = time.perf_counter()-begin
        atomic(destination, report)
        print(json.dumps({"complete": report["complete"], "cells": len(report["cells"]),
                          "contrasts": report["contrasts"], "error": report.get("error"),
                          "wall_s": report["wall_s"]}), flush=True)


if __name__ == "__main__":
    main()
