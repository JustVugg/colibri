"""Held-out successor: reuse native harness, never reset prior experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from run_serving import OUT, Engine, atomic, fingerprint, validate_environment
from token_preflight import check_budgets


def compare(a, b):
    if len(a["requests"]) != 2 or len(b["requests"]) != 2:
        raise RuntimeError("held-out correctness requires both complete requests")
    for x, y in zip(a["requests"], b["requests"]):
        for key in ("output_sha256", "prompt_tokens", "generated_tokens", "limit_reached"):
            if x[key] != y[key]:
                raise RuntimeError(f"held-out correctness mismatch: {key}")
        for key in ("token_hash", "calls", "rng_calls"):
            if x["diagnostic"][key] != y["diagnostic"][key]:
                raise RuntimeError(f"held-out sampler mismatch: {key}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("screen", "profile"), required=True)
    p.add_argument("--completed-only", action="store_true",
                   help="Explicitly apply the documented partial-block continuation, never retry a failed block")
    args = p.parse_args()
    plan_raw = (OUT / "heldout-plan.json").read_bytes()
    plan = json.loads(plan_raw)
    authority = json.loads((OUT / "autonomous-approval.json").read_text())
    assert plan["approval"] == authority["id"]
    build = json.loads((OUT / "serving-build.json").read_text())
    assert build["artifacts"] == plan["artifacts"]
    exe = Path(build["private_directory"]) / "c/candidate.exe"
    for name, item in plan["artifacts"].items():
        if name != "original.exe":
            assert fingerprint(exe.parent / name) == item["sha256"]
    prompts = json.loads((OUT / "heldout-prompts.json").read_text())
    for block in plan["workload_blocks"]:
        assert hashlib.sha256(prompts[block["prompt_key"]].encode()).hexdigest() == block["utf8_sha256"]
    warmup = json.loads((OUT / "serving-prompts.json").read_text())["short"]
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(plan["environment"])
    env["SNAP"] = str(Path(os.environ["LOCALAPPDATA"]) / "Colibri/models/qwen35-9b-q6")
    env["CASCADE_SAMPLE_PROFILE"] = "1" if args.phase == "profile" else "0"
    validate_environment(env)
    output = OUT / f"heldout-{args.phase}.json"
    if output.exists():
        raise RuntimeError("Refusing evidence overwrite or implicit retry")
    ledger_path = OUT / "heldout-start-ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {
        "experiment": plan["id"], "maximum_starts": 10, "attempts": []}
    report = {"experiment": plan["id"], "phase": args.phase,
              "plan_sha256": hashlib.sha256(plan_raw).hexdigest(),
              "runner_sha256": fingerprint(Path(__file__)),
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip(),
              "artifacts": plan["artifacts"], "environment": plan["environment"],
              "runs": [], "pairs": [], "complete": False, "promoted": False,
              "scope": "held-out native Qwen3.5-9B prompt/context/seed confirmation; not other models or G4/G5",
              "isolation": "single experimental engine family; ambient desktop not forcibly excluded"}
    campaign_start = time.perf_counter()
    prior_wall = 0.
    prior = None
    if args.phase == "profile":
        prior = json.loads((OUT / "heldout-screen.json").read_text())
        if args.completed_only:
            continuation = json.loads((OUT / "heldout-continuation.json").read_text())
            assert continuation["parent_experiment"] == plan["id"]
            assert not continuation["retry_failed_block"]
            assert "CONTEXT_EXCEEDED" in prior["error"]["message"]
            assert len(prior["pairs"]) == 2
            report["continuation"] = continuation
        else:
            assert prior["complete"] and not prior.get("error")
        assert prior["plan_sha256"] == report["plan_sha256"]
        prior_wall = prior["total_wall_s"]
    deadline = campaign_start + plan["budget"]["maximum_total_wall_s"] - prior_wall
    if args.phase == "screen":
        cells = [(b["id"], i // 2, flag) for b in plan["workload_blocks"]
                 for i, flag in enumerate(plan["screen"]["process_order_per_block"])]
    else:
        cells = []
        for block in plan["workload_blocks"]:
            if args.completed_only and block["id"] not in continuation["eligible_profile_blocks"]:
                continue
            pairs = [pair for pair in prior["pairs"] if pair["block"] == block["id"]]
            assert len(pairs) == 2
            if all(pair["request_rate_change_pct"] > 0 for pair in pairs):
                cells.append((block["id"], 0, 1))
    selected = {block: prompts[block] for block, _, _ in cells}
    selected["warmup"] = warmup
    report["native_token_preflight"] = check_budgets(
        selected, Path(env["SNAP"]) / "tokenizer.json")
    if not report["native_token_preflight"]["fits_all"]:
        report["error"] = {"type": "NativeTokenBudget", "message": "Capacity preflight rejected before any model start"}
        report["total_wall_s"] = time.perf_counter() - campaign_start
        atomic(output, report)
        raise RuntimeError(report["error"]["message"])
    atomic(output, report)
    try:
        for block, repeat, flag in cells:
            if time.perf_counter() >= deadline:
                raise TimeoutError("held-out total wall budget")
            if len(ledger["attempts"]) >= plan["budget"]["maximum_starts"]:
                raise RuntimeError("held-out start budget exhausted")
            ledger["attempts"].append({"phase": args.phase, "block": block, "repeat": repeat, "radix": flag})
            atomic(ledger_path, ledger)
            run = {"block": block, "repeat": repeat, "radix": flag, "requests": [], "complete": False}
            report["runs"].append(run)
            atomic(output, report)
            engine = None
            try:
                engine = Engine(exe, dict(env, DORY_CPU_SAMPLE_RADIX=str(flag)),
                                timeout_s=min(240, deadline - time.perf_counter()))
                run["pid"] = engine.proc.pid
                run["load_s"] = engine.load_s
                run["loaded_modules"] = engine.modules
                for name, module in engine.modules.items():
                    assert Path(module["path"]).parent == exe.parent
                    assert module["sha256"] == plan["artifacts"][name]["sha256"]
                run["warmup"] = engine.ask("warmup", warmup, 8, 0.)
                assert run["warmup"]["prompt_tokens"] == report["native_token_preflight"]["prompts"]["warmup"]["native_prompt_tokens"]
                assert any(re.search(r"\[chain\] qwen36: 32 layers on CUDA device", s) for s in engine.logs)
                for name, temperature in (("greedy", 0.), ("sampled", .7)):
                    result = engine.ask(name, prompts[block], 32, temperature)
                    assert result["prompt_tokens"] == report["native_token_preflight"]["prompts"][block]["native_prompt_tokens"]
                    if result["prompt_tokens"] + 32 > 2048:
                        raise RuntimeError("held-out prompt capacity; no truncation/shape reduction permitted")
                    diag = result["diagnostic"]
                    assert diag and diag["radix"] == flag and diag["profile"] == (args.phase == "profile")
                    assert diag["rng_calls"] == (0 if temperature == 0 else diag["calls"])
                    if result["generated_tokens"] < 8:
                        raise RuntimeError("insufficient held-out continuation; do not select another seed/prompt")
                    run["requests"].append(result)
                run["complete"] = True
            finally:
                if engine:
                    engine.close()
                    run["exit_code"] = engine.proc.returncode
                    run["owned_process_exited"] = engine.proc.poll() is not None
                    run["memory"] = engine.observer.summary()
                    log = exe.parent.parent / f'heldout-{args.phase}-{block}-{repeat}-{flag}.log'
                    raw = "\n".join(engine.logs)
                    log.write_text(raw + "\n", encoding="utf-8")
                    run["private_log_basename"] = log.name
                    run["private_log_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
                    series = exe.parent.parent / f'heldout-{args.phase}-{block}-{repeat}-{flag}-memory.json'
                    atomic(series, {"samples": engine.observer.samples})
                    run["private_memory_series_basename"] = series.name
                    run["private_memory_series_sha256"] = fingerprint(series)
                    run["fallback_errors"] = sum(bool(re.search(
                        r"chain stays off|per-matrix path|device was lost|rebuilding.*CPU|CUDA error|-- stopping",
                        s, re.I)) for s in engine.logs)
                    assert not run["fallback_errors"]
                    assert run["owned_process_exited"] and run["exit_code"] == 0
            if args.phase == "screen":
                group = [r for r in report["runs"] if r["block"] == block and r["repeat"] == repeat]
                if len(group) == 2:
                    off = next(r for r in group if r["radix"] == 0)
                    on = next(r for r in group if r["radix"] == 1)
                    compare(off, on)
                    report["pairs"].append({
                        "block": block, "repeat": repeat, "exact_outputs_tokens_stops_rng_calls": True,
                        "request_rate_change_pct": 100*(off["requests"][1]["wall_s"]/on["requests"][1]["wall_s"]-1),
                        "greedy_control_change_pct": 100*(off["requests"][0]["wall_s"]/on["requests"][0]["wall_s"]-1)})
            else:
                matching = [r for r in prior["runs"] if r["block"] == block and r["radix"] == 1]
                assert len(matching) == 2
                for reference in matching:
                    compare(reference, run)
                run["profile_off_trajectory_matches"] = True
            atomic(output, report)
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["total_wall_s"] = time.perf_counter() - campaign_start
        atomic(output, report)
        print(json.dumps({"phase": args.phase, "complete": report["complete"],
                          "runs": len(report["runs"]), "error": report.get("error"),
                          "wall_s": report["total_wall_s"]}), flush=True)


if __name__ == "__main__":
    main()
