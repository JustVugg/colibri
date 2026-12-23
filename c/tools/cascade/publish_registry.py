"""Adapt immutable Dory records without editing the donor workspace."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/experiments/cascade"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    rev = git("rev-parse", "f84e14b1").decode().strip()
    source_path = "docs/experiments/dory-native/TRANSFER_REGISTRY.json"
    source_bytes = git("show", f"{rev}:{source_path}")
    donor = json.loads(source_bytes)
    result = json.loads((OUT / "sample-screen.json").read_text())
    contrasts = json.loads((OUT / "contrasts.json").read_text())
    negative = next(c for c in contrasts["cases"] if c["vocab"] == 248320 and
                    c["shape"] == "peaked" and c["temperature"] == .7 and c["top_p"] == .9)
    cues = []
    for original_id in ("M01", "M02", "M03", "M04", "M05"):
        original = next(m for m in donor["mechanisms"] if m["id"] == original_id)
        evidence = [e for e in donor["evidence"] if e["id"] in original["evidence"]]
        verified_evidence = []
        for e in evidence:
            data = git("show", f'{rev}:{e["path"]}')
            verified_evidence.append({
                "id": e["id"], "path": e["path"], "snapshot_commit": rev,
                "sha256": hashlib.sha256(data).hexdigest(),
                "status": "Git object exists and bytes hashed; measurement not independently reproduced"})
        cues.append({
            "id": "DORY-" + original_id, "version": 1,
            "original_mechanism_id": original_id,
            "source_commit": rev, "source_registry_id": donor["registry_id"],
            "source_locus": original["sources"],
            "model_backend_hardware": {
                "model": "Dory", "backend": "CPU" if original_id == "M03" else "CUDA",
                "hardware": "unknown in imported record; do not infer from recipient"},
            "workload": "See immutable original local_observation and evidence scope",
            "bottleneck": original["name"],
            "hypothesis": original["conditional_prior"],
            "baseline": original["commit_anchor"],
            "measurements": {"kind": "donor reported, not independently rerun",
                             "summary": original["local_observation"]},
            "uncertainty": original["conditional_prior"]["range"],
            "constraints": original["dependencies"],
            "failures": original["negative_transfer_flags"],
            "evidence_links": verified_evidence, "proposed_transfer_scope": original["adaptation"],
            "provenance": {"registry_git_blob": git("rev-parse", f"{rev}:{source_path}").decode().strip(),
                           "registry_sha256": hashlib.sha256(source_bytes).hexdigest(),
                           "verified": "Registry Git object read; donor source loci are references, not exhaustive independent code audit; donor performance not rerun"},
            "cascade": {
                "owner": "Cascade", "candidate_targets": ["Q36", "INK2", "Q38"],
                "predicted_effects": original["conditional_prior"],
                "minimum_test": original["minimal_matched_test_plan"],
                "actual_results": "sample-screen.json" if original_id == "M03" else None,
                "regression": "three sampler oracle runs; no full model regression" if original_id == "M03" else None,
                "confidence": "bounded synthetic evidence" if original_id == "M03" else "source-only",
                "acceptance_status": "qualified_component_only" if original_id == "M03" else "deferred",
                "pr": "https://github.com/JustVugg/colibri/pull/3161",
                "next_actions": ["Matched Q36 serving and peak RAM before promotion"] if original_id == "M03"
                                else ["Resolve recipient dispatch/identity before timing"],
            },
        })
    registry = {
        "schema_version": 1, "registry_id": "COLIBRI-CASCADE-001",
        "integration_base": git("rev-parse", "ab98f29f").decode().strip(),
        "branch": "feat/colibri-optimisation-cascade",
        "ownership": {"source_evidence": "Dory", "cross_model_tests": "Cascade",
                      "shared_code_integration_owner": "parent (Dory coordinating session); Cascade submits isolated proposals",
                      "review_gate": "Colibri maintainer; no self-review or deployment claim"},
        "deduplication": "source registry ID + original mechanism ID + source Git blob; revisions append, never overwrite original",
        "required_cue_fields": ["id", "version", "source_commit", "source_locus",
            "model_backend_hardware", "workload", "bottleneck", "hypothesis", "baseline",
            "measurements", "uncertainty", "constraints", "failures", "evidence_links",
            "proposed_transfer_scope", "provenance", "cascade"],
        "required_cascade_fields": ["candidate_targets", "predicted_effects", "minimum_test",
            "actual_results", "regression", "confidence", "acceptance_status", "pr", "next_actions"],
        "cues": cues,
        "compatibility": {
            "Q36": {"M01": "conditional_exact_float_Q5_Q6", "M02": "conditional_exact_float_Q5_Q6",
                    "M03": "synthetic_qualified_not_model_qualified", "M04": "already_present", "M05": "arithmetic_mismatch"},
            "INK2": {"M01": "conditional_dispatch", "M02": "conditional_dispatch",
                     "M03": "reject_blind_transfer_RNG_ties", "M04": "lifetime_audit_required", "M05": "arithmetic_mismatch"},
            "Q38": {"M01": "conditional_dispatch", "M02": "conditional_dispatch",
                    "M03": "reject_blind_transfer_CDF_order", "M04": "already_present", "M05": "arithmetic_mismatch"},
            "llama.cpp": {"M03": "different_sampler_RNG_contract_no_drop_in_transfer"}},
        "dependency_edges": [["provenance", "dispatch"], ["dispatch", "oracle"], ["oracle", "screen"],
            ["screen", "model_correctness"], ["model_correctness", "serving"],
            ["serving", "regression"], ["regression", "review"], ["review", "promotion"],
            ["M02", "reassess_sampler_fraction"], ["M04", "batch_capacity"], ["batch_capacity", "cancel_memory_gates"]],
        "ranking": [
            {"id": "DORY-M03", "rank": 1, "coverage": "Q36; others excluded", "benefit": "conditional sort work reduction",
             "confidence": "highest source equivalence", "cost": "low CPU-only", "risk": "scratch/portability; no production edit"},
            {"id": "DORY-M01", "rank": 2, "coverage": "eligible CUDA formats", "benefit": "unknown recipient",
             "confidence": "conditional", "cost": "inventory then GPU", "risk": "resource/precision"},
            {"id": "DORY-M02", "rank": 3, "coverage": "eligible CUDA serial formats", "benefit": "unknown recipient",
             "confidence": "conditional", "cost": "inventory then GPU", "risk": "dispatch"},
            {"id": "DORY-M04", "rank": 4, "coverage": "Qwen already present", "benefit": "no duplicate implementation",
             "confidence": "source audit", "cost": "lifetime audit", "risk": "double free"},
            {"id": "DORY-M05", "rank": 5, "coverage": "Dory arithmetic only", "benefit": "unknown recipient",
             "confidence": "low", "cost": "new arithmetic proof", "risk": "normalization mismatch"}],
        "feedback": [
            {"id": "CASCADE-FB-001", "to": "Dory", "kind": "negative_transfer",
             "finding": f'Q36-size peaked nucleus same-build median {negative["same_build_median_pct"]:+.2f}%; noisy pairs cross zero, no useful gain established',
             "evidence": "contrasts.json", "next": "Use reached rank size/sample regime, not vocabulary alone, to select follow-on"},
            {"id": "CASCADE-FB-002", "to": "Dory", "kind": "opportunity",
             "finding": "Q36-size sort-heavy synthetic paths improve with exact tokens/RNG; forward and serving effects unknown",
             "evidence": "sample-screen.json", "next": "One held-out matched Q36 serving test; preserve upstream dump behavior"},
            {"id": "CASCADE-FB-003", "to": "Dory", "kind": "provenance_gap",
             "finding": "Archived llama pin requested sampling source returned 404; independent current pin uses src/llama-sampler.cpp",
             "evidence": "LANDSCAPE.md", "next": "Repair external source locators without rewriting historical results"}],
        "coverage": {"synthetic_cases": len(result["cases"]), "oracle_runs": len(result["oracle"]),
                     "full_model_runs": 0, "production_changes": 0,
                     "overall_model_gain": None, "experimental_effort_saved": None,
                     "efficiency": "Bounded one mechanism and two vocabulary sizes; avoided unsupported Inkling/Q38 sweeps, no time saving quantified"},
        "open_risks": result["unmeasured"] + ["external human review pending", "no cross-hardware qualification"],
    }
    registry["procedure"] = {
        "reuse": "ADAPTIVE_TRANSFER_DOE; existing Dory G0-G5",
        "governance_source_commit": rev,
        "governance_paths": ["DORY_OPTIMISATION.pdl.json", "SEQUENTIAL_DOE.md",
            "CAUSAL_MODEL.md", "OPTIMIZATION_LEDGER.md", "COORDINATION.md",
            "ROADMAP.md", "LANDSCAPE.md", "TRANSFER_REGISTRY.json",
            "CALR_ROUTE.md", "WORKLOAD_MANIFEST.json"],
        "gate_status": {"G0": "partial: source applicability; model affected fraction unknown",
                        "G1": "bounded sampler oracle; see edge checks",
                        "G2": "not run: no short/long model inference",
                        "G3": "not run", "G4": "not run", "G5": "not run"},
        "assurance_streak_credits": 0, "canonical_compliance": "not claimed",
        "NO_CHANGE": "retained production baseline; selected pending serving evidence",
        "minimal_fix": "test-only sort substitution, preserving upstream compat/dump",
        "alternative": "device sampling deferred: RNG/arithmetic/ABI cost exceeds this pilot",
        "affected_fraction": None,
        "Amdahl_bound": "1/(1-f+f/k); recipient end-to-end fraction f unknown, no numeric aggregate prediction",
        "interaction_design": "one algorithm factor only; sample regimes/vocabulary are workload blocks, not replicates; no combined factor claim",
    }
    registry["source_snapshot_sha256"] = hashlib.sha256(source_bytes).hexdigest()
    registry["procedure"]["governance_sha256"] = {
        p: hashlib.sha256(git("show", f"{rev}:docs/experiments/dory-native/{p}")).hexdigest()
        for p in registry["procedure"]["governance_paths"]}
    registry["source_canonical_sha256"] = hashlib.sha256(
        json.dumps(donor, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    registry["procedure"]["gate_status"]["G1"] = "bounded PASS: 1612-draw oracle in three arms; complete ranks/edge/fallback/RNG/TLS 609 checks in three selector modes"
    registry["evidence_cost"] = {
        "fresh_timed_processes": 270, "timed_draws": 810, "gpu_jobs": 0,
        "timed_sampler_roi_seconds": contrasts["timed_roi_seconds"],
        "total_setup_build_wall_seconds": None,
        "failures": ["Windows large-file flag missing before timing; repaired",
                     "Edge fixture invocation omitted mode; corrected; no test result from invalid invocation"],
        "interference": "No live process monitor during timings; queue documented idle on initial inspection. End-of-test process check found no Dory/Colibri/compiler/profiler processes. This is not continuous isolation proof.",
        "uncertainty": "Five fresh paired processes per block, raw pairs/dispersion retained; no fitted posterior or cross-model aggregate"}
    registry["live_recheck"] = {
        "dory_head": "6e39487b9ff9c7c5b811b4298b944c81955da520",
        "relation": "One concurrent UI/model-switch repair after frozen donor; git diff is empty for shared sampler, transfer registry and GPU coordination",
        "decision": "Keep original frozen evidence; do not merge concurrent Dory changes"}
    registry["recipient_hardware_receipt"] = {
        "cpu": "AMD Ryzen Threadripper PRO 9955WX 16-Cores",
        "cores": 16, "logical_processors": 32,
        "source": "Win32_Processor read after screen, same host; no continuous load monitor",
        "gpu": "not used"}
    registry["publication"] = {
        "pr": "https://github.com/JustVugg/colibri/pull/3161",
        "state": "draft; human review pending",
        "feedback": "docs/experiments/cascade/DORY_FEEDBACK.md",
        "dory_issue_delivery": "Attempt failed: g-damilano/colibri has issues disabled. Feedback is published on the Cascade branch and PR, not acknowledged by Dory.",
        "integration": "not merged; parent shared-code approval and GPU admission pending"}
    admission_path = OUT / "serving-admission.json"
    if admission_path.exists():
        admission = json.loads(admission_path.read_text())
        registry["next_experiment"] = {
            "id": admission["id"], "plan": "docs/experiments/cascade/serving-admission.json",
            "status": admission["status"], "approval_receipt": admission["approval_receipt"],
            "request_url": admission["request_url"],
            "inventory": "docs/experiments/cascade/recipient-inventory.json",
            "local_candidate_catalog": "docs/experiments/cascade/local-model-candidates.json",
            "model": admission["target"]["model"],
            "weights_sha256": admission["target"]["weights_sha256"],
            "gpu_jobs_launched": 0, "model_gain": None}
        registry["compatibility"]["Qwen3.5-9B-Q6_K"] = {
            "engine": "qwen36", "M03": "source compatible and file inventoried; model execution pending admission"}
    summary_path = OUT / "serving-summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        screen = json.loads((OUT / "serving-screen.json").read_text())
        diagnostic = json.loads((OUT / "serving-diagnostic.json").read_text())
        ledger = json.loads((OUT / "serving-start-ledger.json").read_text())
        registry["native_transfer_trials"] = [{
            "id": summary["experiment"], "recipient": "Qwen3.5-9B-Q6_K", "mechanism": "M03",
            "observed": summary["blocks"], "evidence": [
                "docs/experiments/cascade/serving-diagnostic.json",
                "docs/experiments/cascade/serving-screen.json",
                "docs/experiments/cascade/serving-summary.json",
                "docs/experiments/cascade/serving-build.json",
                "docs/experiments/cascade/serving-edges.json",
                "docs/experiments/cascade/serving-preservation.json",
                "docs/experiments/cascade/serving-runtime-audit.json",
                "docs/experiments/cascade/serving-diagnostic-setup-rejected.json"],
            "screen_runner_source_commit": git("rev-parse", "f3a898cf").decode().strip(),
            "backend_provenance": summary["backend_provenance"],
            "limitations": summary["limitations"],
            "production_accepted": False, "G3_G4_G5": "pending",
            "residual_bottleneck": {
                "kind": "inferred, not post-change profiling",
                "prediction": "Smaller sampler cost should expose more forward/prefill time, especially long context",
                "next_action": "Measure candidate-on decomposition during held-out confirmation; do not add isolated gains"}}]
        registry["coverage"]["full_model_runs"] = sum(r["complete"] for r in diagnostic["runs"] + screen["runs"])
        registry["coverage"]["full_model_run_scope"] = "10 successful native serving processes, one recipient, no full-suite G5 qualification"
        registry["evidence_cost"]["native_starts_including_rejected_setup"] = len(ledger["attempts"])
        registry["evidence_cost"]["native_serving_cost"] = summary["cost"]
        registry["procedure"]["gate_status"]["G0"] = "Measured native whole-sampler fractions at two histories; no family-wide affected fraction"
        registry["procedure"]["gate_status"]["G1"] = "Serving-config sampler oracle pass; paired actual token/output/RNG-call equality, not full-vector forward-state qualification"
        registry["procedure"]["gate_status"]["G2"] = "Four same-build native full-sort serving pairs, positive effects in both histories; limited ambient-desktop screen, not exclusive-device qualification"
        registry["procedure"]["NO_CHANGE"] = "Production incumbent retained; promising G2 candidate advances to held-out G3 before shared-code integration"
        registry["compatibility"]["Qwen3.5-9B-Q6_K"]["M03"] = "promising native full-sort G2; greedy unchanged; other regimes unqualified"
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 2
        cue["cascade"].update({
            "actual_results": ["sample-screen.json", "serving-diagnostic.json", "serving-screen.json", "serving-summary.json"],
            "regression": "Paired outputs/tokens/counts/stops/RNG calls agree; no API/tool/cancel/full-suite G5",
            "confidence": "two balanced process pairs per history; model/hardware/regime bounded, no confidence interval",
            "acceptance_status": "promising_recipient_native_G2_not_promoted",
            "next_actions": ["Held-out context/prompt and candidate-on bottleneck reprofile",
                             "Confirm attention-only Qwen3 recipient if useful, then shared default-off G4/G5"]})
        registry["feedback"].append({
            "id": "CASCADE-FB-004", "to": "Dory", "kind": "measured_recipient_transfer",
            "finding": "Qwen3.5-9B through qwen36 reaches same sampler: four full-sort serving pairs agree on outputs/tokens/RNG calls and improve native request rate at both histories",
            "evidence": "serving-summary.json", "limits": summary["limitations"],
            "next": "Use measured recipient sampler fractions rather than copying Dory percentages; preserve unsupported nucleus/Inkling/Q38 transfers"})
        registry["feedback"].append({
            "id": "CASCADE-FB-005", "to": "Dory", "kind": "experimental_infrastructure",
            "finding": "Native Q36 requires both COLI_CUDA=1 and COLI_CUDA_CHAIN=1. One rejected setup exposed the distinction.",
            "evidence": "serving-diagnostic-setup-rejected.json",
            "implemented_guard": "run_serving.validate_environment rejects missing native enable or mismatched cache/speculation/concurrency before process spawn",
            "effort_saved": None, "next": "Reuse source-derived launch contracts, but continue verifying reached runtime routes and loaded artifact identity"})
        registry["next_experiment"]["status"] = "G2_SCREEN_COMPLETED_PENDING_HELD_OUT_G3"
        registry["next_experiment"]["model_gain"] = None
        registry["next_experiment"]["per_block_results"] = "serving-summary.json"
        registry["next_experiment"]["gpu_jobs_launched"] = 10
        registry["publication"]["integration"] = "G2 evidence published on isolated branch; not merged, reviewed or installed"
    holdout_path = OUT / "heldout-summary.json"
    if holdout_path.exists():
        held = json.loads(holdout_path.read_text())
        hs = json.loads((OUT / "heldout-screen.json").read_text())
        hp = json.loads((OUT / "heldout-profile.json").read_text())
        completed = sum(r["complete"] for r in hs["runs"] + hp["runs"])
        registry["held_out_trials"] = [{
            "id": held["experiment"], "observed": held["blocks"],
            "screen_complete": held["screen_complete"], "failure": held["screen_failure"],
            "continuation": held["partial_continuation"], "cost": held["cost"],
            "decision": "263-token seed73 confirmation; 2083-token capacity rejection preserved; no full G3 or promotion",
            "evidence": ["heldout-plan.json", "heldout-screen.json", "heldout-profile.json",
                         "heldout-summary.json", "heldout-runtime-audit.json", "heldout-preservation.json"],
            "limitations": held["limits"], "production_accepted": False}]
        registry["coverage"]["full_model_runs"] += completed
        registry["coverage"]["full_model_run_scope"] = "15 successful native serving processes across G2/partial held-out confirmation, one recipient; not G5"
        registry["coverage"]["held_out_successful_processes"] = completed
        registry["evidence_cost"]["held_out_campaign"] = held["cost"]
        registry["evidence_cost"]["native_total_starts_including_setup_and_capacity_rejects"] = 17
        registry["procedure"]["gate_status"]["G3"] = "Partial:263 native tokens/new prompt/seed73 confirmed;2083-token block rejected at cap2048 without retry; other models/precision/depth unqualified"
        registry["procedure"]["gate_status"]["G4"] = "not run: retained shared production implementation remains next"
        registry["dependency_edges"].extend([["native_token_budget", "model_launch"], ["model_launch", "serving"]])
        registry["compatibility"]["Qwen3.5-9B-Q6_K"]["M03"] = "G2 plus263-token seed73 confirmation, candidate-on sampler/request16.06%; not whole-family or G4/G5"
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 3
        cue["cascade"]["actual_results"].extend(["heldout-screen.json", "heldout-profile.json", "heldout-summary.json"])
        cue["cascade"]["acceptance_status"] = "partial_held_out_confirmation_not_production_accepted"
        cue["cascade"]["next_actions"] = [
            "Retain exact default-off helper in shared source; test actual retained build before G4/G5",
            "Use native tokenizer-only budget checks before future GPU startup",
            "Do not spend a device-sampler rewrite without isolating residual transfer/sync costs"]
        registry["feedback"].extend([
            {"id": "CASCADE-FB-006", "to": "Dory", "kind": "held_out_confirmation_and_reprofile",
             "finding": "263-token held-out prompt/seed73 gives+122.15/+123.08% native request rate; candidate CPU sampler16.06% request/19.57% decode wall. Remainder is not a GPU-kernel profile.",
             "evidence": "heldout-summary.json", "decision": "Prioritize retaining shared mechanism and G4/G5; no additive gain or complete G3 claim"},
            {"id": "CASCADE-FB-007", "to": "Dory", "kind": "negative_capacity_and_infrastructure",
             "finding": "Frozen long prompt has2083 native tokens, exceeds2048 capacity. Cancelled without trimming/retry; native CPU-only token-budget probe matches all four observed counts and rejects it with zero model/GPU starts.",
             "evidence": ["heldout-screen.json", "token-budget-qualification.json", "heldout-token-preflight.json"],
             "effort_saved": None, "decision": "Reuse registered JSON native tokenizer for preflight; no fake elapsed-hours saving"}])
        registry["experimental_infrastructure"] = {
            "native_token_budget": {
                "implementation": "c/tools/cascade/token_budget.c",
                "launch_guard": "c/tools/cascade/token_preflight.py and run_holdout.py",
                "qualified_route": "registered Qwen JSON tokenizer, raw native prompt, no implicit BOS",
                "evidence": ["token-budget-qualification.json", "heldout-token-preflight.json"],
                "applied_to_original_heldout_screen": False,
                "models_loaded_for_qualification": 0, "gpu_jobs_for_qualification": 0,
                "measured_experiment_hours_saved": None}}
        registry["next_experiment"] = {
            "id": "CASCADE-Q36-G4-PROPOSAL", "status": "NEXT_SOURCE_QUALIFICATION_NOT_EXECUTED",
            "minimum_test": "Retain measured guarded radix helper default-off in shared qwen36_sample.h; exact-config rank/RNG tests, then retained-path native correctness/API/cancel and configured regression before integration",
            "owner": "Cascade proposal, parent shared-code integration; user standing autonomous-development authority",
            "gpu_jobs_launched": 0, "model_gain": None, "production_accepted": False,
            "risks": ["backend binary source revision unknown", "full-vector/API/lifecycle/configured G5 still missing"],
            "pr": "https://github.com/JustVugg/colibri/pull/3161"}
        registry["publication"]["integration"] = "G2 plus partial held-out/reprofile evidence on isolated branch; no reviewed merge, G4/G5 or installation"
    donor_refresh = OUT / "donor-refresh.json"
    if donor_refresh.exists():
        refresh = json.loads(donor_refresh.read_text())
        registry["donor_refresh"] = {
            "receipt": donor_refresh.name, "id": refresh["id"],
            "source_commit": refresh["source_commit"],
            "documents_hashed": len(refresh["inventory"]),
            "mechanisms_indexed": len(refresh["mechanism_index"]),
            "scope": refresh["scope"], "decision": refresh["decision"],
            "next_rank": refresh["next_rank"], "new_target_gain": None}
    retained_path = OUT / "retained-summary.json"
    if retained_path.exists():
        retained = json.loads(retained_path.read_text())
        build = json.loads((OUT / "retained-build.json").read_text())
        registry["retained_implementation"] = {
            "id": retained["experiment"], "source_commit": retained["source_commit"],
            "source_paths": ["c/qwen36_sample.h", "c/coli_env.h"],
            "test_build_paths": ["c/Makefile", "c/tests/test_qwen36_sample_radix.c", "c/tests/test_qwen36_sample_radix.py"],
            "default": retained["default"], "normal_host_no_prototype_wrapper": True,
            "artifacts": build["artifacts"], "backend_provenance": build["backend_provenance"],
            "G4": retained["G4"], "G5": retained["G5"], "limits": retained["limits"],
            "evidence": ["retained-plan.json", "retained-build.json", "retained-native.json",
                         "retained-summary.json", "retained-runtime-audit.json", "retained-preservation.json"],
            "production_source_on_branch": True, "reviewed_integration": False,
            "default_promoted": False, "installed": False}
        registry["coverage"]["production_changes"] = 2
        registry["coverage"]["production_change_scope"] = "Two runtime source files on isolated branch, default off; build/test/docs also updated. No installed changes."
        registry["coverage"]["full_model_runs"] += 4
        registry["coverage"]["full_model_run_scope"] = "19 successful native processes across prototype/partial held-out/retained paths; one recipient, not G5"
        registry["coverage"]["retained_path_model_starts"] = 4
        registry["evidence_cost"]["retained_source_and_native"] = retained["cost"]
        registry["evidence_cost"]["native_total_starts_including_setup_and_capacity_rejects"] = 21
        registry["procedure"]["gate_status"]["G4"] = retained["G4"] + "; actual default/explicit-off/on and four-corner prefix paths reached"
        registry["procedure"]["gate_status"]["G5"] = retained["G5"]
        registry["procedure"]["NO_CHANGE"] = "Installed incumbent retained; shared branch code default off. Source qualified only for bounded G4 scope, no reviewed merge."
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 4
        cue["cascade"]["actual_results"].extend(["retained-build.json", "retained-native.json", "retained-summary.json"])
        cue["cascade"]["acceptance_status"] = "retained_default_off_bounded_G4_G5_pending"
        cue["cascade"]["regression"] = "Actual retained-header1612-draw and609-check gates x3; normal-host prefix x radix four corners; no full configured G5 credit"
        cue["cascade"]["next_actions"] = ["Freeze configured G5 scope, mandatory fixtures and API/tools/cancel/default/rollback audits",
                                          "Keep default off and installed reference untouched until reviewed integration"]
        registry["compatibility"]["Q36"]["M03"] = "shared default-off source; Qwen3.5-9B retained path checked, other recipients unqualified"
        registry["compatibility"]["Qwen3.5-9B-Q6_K"]["M03"] = "bounded retained-header CPU and native CUDA/prefix G4 checked; G5 pending"
        registry["feedback"].append({
            "id": "CASCADE-FB-008", "to": "Dory", "kind": "retained_shared_source_and_interaction",
            "finding": "Measured helper retained on integration-base branch without prototype profiling wrapper; original logit-dump/equations preserved. Default absent/0 stays qsort; exact1 opt-in. Four native prefix x radix corners match prototype outputs/counts/stops.",
            "evidence": "retained-summary.json", "source_commit": retained["source_commit"],
            "limits": retained["limits"], "next": "Selectively review shared source/test commit; do not overwrite Dory branch or infer G5/default promotion"})
        registry["next_experiment"] = {
            "id": "CASCADE-Q36-G5-PROPOSAL", "status": "CONFIGURED_REGRESSION_SCOPE_NEXT_NOT_EXECUTED",
            "minimum_test": "Frozen private retained-source build, mandatory sampler/rank and Qwen fixtures, configured regression/API/tools/cancel/default/rollback scope; preserve skips and baseline failures",
            "owner": "Cascade qualification proposal; parent/maintainer reviewed shared-code integration",
            "gpu_jobs_launched": 0, "model_gain": None, "production_accepted": False,
            "risks": retained["limits"], "pr": "https://github.com/JustVugg/colibri/pull/3161"}
        registry["publication"]["integration"] = "Shared default-off source retained and bounded G4 qualified on isolated branch; full G5/review/merge/installation remain pending"
    regression_path = OUT / "regression-summary.json"
    if regression_path.exists():
        regression = json.loads(regression_path.read_text())
        registry["configured_CPU_regression"] = {
            "id": regression["experiment"], "source_commit": regression["source_commit"],
            "evidence": ["regression-plan.json", "regression-preflight.json",
                         "regression-cpu.json", "regression-summary.json",
                         "regression-triage.json", "REGRESSION_RESULTS.md"],
            "completed": regression["completed"],
            "python_counts": regression["python_counts"],
            "python_tests_run": regression["python_tests_run"],
            "native_steps": [{k: s[k] for k in ("name", "exit_code", "timed_out")} for s in regression["steps"]],
            "G5": regression["G5"], "attribution": regression["attribution"],
            "limits": regression["limits"], "GPU_model_starts": 0,
            "installed_changes": False, "promoted": False}
        registry["procedure"]["gate_status"]["G5"] = regression["G5"]
        registry["next_experiment"]["status"] = "CPU_BLOCK_EXECUTED_REQUIRED_G5_GAPS_OPEN"
        registry["next_experiment"]["minimum_test"] = "Resolve decision-relevant required-fixture and observed baseline failures before any full G5 claim; no automatic timing retry"
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 5
        cue["cascade"]["actual_results"].append("regression-summary.json")
        cue["cascade"]["next_actions"] = [
            "Resolve required-fixture and baseline-discrimination gaps recorded in regression-summary.json",
            "Keep default off; no full G5, reviewed merge or installation credit"]
        registry["evidence_cost"]["configured_CPU_regression"] = {
            "wall_s": regression["wall_s"], "GPU_model_starts": 0,
            "no_implicit_retry": True, "raw_receipt_sha256": regression["raw_receipt_sha256"]}
        registry["feedback"].append({
            "id": "CASCADE-FB-009", "to": "Dory", "kind": "configured_CPU_regression_scope",
            "finding": "Frozen CPU regression with individual outcomes; missing fixtures and failures are not credited as passes or attributed to radix.",
            "evidence": "regression-summary.json", "G5": regression["G5"],
            "next": "Resolve decision-relevant required-fixture/baseline gaps only; no repeat performance sweep"})
    discrimination_path = OUT / "discrimination-summary.json"
    if discrimination_path.exists():
        discrimination = json.loads(discrimination_path.read_text())
        registry["regression_discrimination"] = {
            "id": discrimination["experiment"],
            "evidence": ["discrimination-plan.json", "discrimination-results.json",
                         "discrimination-summary.json", "DISCRIMINATION_RESULTS.md"],
            "original_baseline_reproduced_all_prior_negative_ids": discrimination["original_baseline_reproduced_all_prior_negative_ids"],
            "corrected_pair_identical_test_status_signatures": discrimination["corrected_pair_identical_test_status_signatures"],
            "remaining_corrected_retained_negatives": discrimination["corrected_retained_negatives"],
            "G5": "HOLD", "old_negatives_waived": False, "cost": discrimination["cost"]}
        registry["evidence_cost"]["failure_only_discrimination"] = discrimination["cost"]
        registry["next_experiment"]["status"] = "BASELINE_DISCRIMINATED_REQUIRED_FIXTURE_GAPS_OPEN"
        registry["next_experiment"]["minimum_test"] = "Resolve remaining baseline platform/teardown and mandatory generated Qwen fixture gaps, then missing configured model/API/tool/cancel checks. No full-suite or timing retry credited."
        registry["feedback"].append({
            "id": "CASCADE-FB-010", "to": "Dory", "kind": "matched_failure_discrimination",
            "evidence": "discrimination-summary.json",
            "finding": discrimination["interpretation"],
            "remaining": discrimination["corrected_retained_negatives"],
            "G5": "HOLD; no prior negative waived"})
    fixture_repair_path = OUT / "fixture-repair-results.json"
    if fixture_repair_path.exists():
        repair = json.loads(fixture_repair_path.read_text())
        registry["fixture_repairs"] = {
            "id": repair["experiment"], "source_commit": repair["source_commit"],
            "evidence": ["fixture-repair-plan.json", "fixture-repair-results.json"],
            "counts": repair["counts"], "tests_run": repair["tests_run"],
            "hostile_environment": repair["hostile_environment"],
            "production_changes": False, "old_negatives_waived": False,
            "scope": "OMP test isolation, complete native path assertion and owned-Popen server cleanup only",
            "G5": "HOLD"}
        registry["evidence_cost"]["fixture_repairs"] = {"wall_s": repair["wall_s"], "GPU_jobs": 0}
        receipts = []
        for name in ("qwen-fixture-build.json", "qwen-fixture-build-v2.json", "qwen-fixture-build-v3.json"):
            path = OUT / name
            if path.exists():
                generated = json.loads(path.read_text())
                receipts.append({"evidence": name, "id": generated["experiment"],
                                 "complete": generated["complete"], "error": generated.get("error"),
                                 "wall_s": generated["wall_s"], "source_commit": generated["source_commit"]})
        registry["generated_fixture_provisioning"] = {
            "attempts": receipts, "last_stage_complete": bool(receipts and receipts[-1]["complete"]),
            "scope": "Private CPU environment and independent existing Torch full-reference recipe; not cross-model performance or completed G5"}
        registry["evidence_cost"]["generated_fixture_provisioning"] = {
            "wall_s": sum(r["wall_s"] for r in receipts), "GPU_jobs": 0,
            "setup_failures_preserved": sum(not r["complete"] for r in receipts)}
        mandatory_path = OUT / "qwen-mandatory-results.json"
        if mandatory_path.exists():
            mandatory = json.loads(mandatory_path.read_text())
            registry["mandatory_Qwen_fixture_block"] = {
                "id": mandatory["experiment"], "source_commit": mandatory["source_commit"],
                "evidence": ["qwen-mandatory-plan.json", "qwen-mandatory-results.json"],
                "complete": mandatory["complete"], "error": mandatory.get("error"),
                "arms": [{"selector": r["selector"], "tests_run": r.get("tests_run"),
                          "counts": r.get("counts")} for r in mandatory["arms"]],
                "G5": mandatory["G5"], "promoted": False}
            registry["evidence_cost"]["mandatory_Qwen_fixture_block"] = {"wall_s": mandatory["wall_s"], "GPU_jobs": 0}
        enabled_path = OUT / "qwen-enabled-results.json"
        if enabled_path.exists():
            enabled = json.loads(enabled_path.read_text())
            registry["Qwen_enabled_continuation"] = {
                "id": enabled["experiment"], "complete": enabled["complete"],
                "evidence": ["qwen-enabled-plan.json", "qwen-enabled-results.json"],
                "source_commit": enabled["source_commit"], "counts": enabled.get("counts"),
                "excluded_capability": enabled["excluded_capability"],
                "old_skip_waived": False, "G5": "HOLD"}
            registry["evidence_cost"]["Qwen_enabled_continuation"] = {"wall_s": enabled["wall_s"], "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "FIXTURE_REPAIRS_VALIDATED_GENERATED_QWEN_G5_SCOPE_OPEN"
        registry["next_experiment"]["minimum_test"] = "Fresh full configured regression using pinned independent fixtures and explicit capability/skip ledger; actual-recipient HTTP/tool/cancel/default/rollback artifact audit remains separate"
        enabled_passed = enabled_path.exists() and json.loads(enabled_path.read_text())["complete"]
        registry["procedure"]["gate_status"]["G5"] = (
            "HOLD:28 fixture-repair tests pass; independent generated Qwen fixtures ready;78 executed methods pass unset/on in separately frozen blocks, one unsupported capability skip retained. Full configured and actual-recipient HTTP/tool/cancel/default/rollback scope open."
            if receipts and receipts[-1]["complete"] and enabled_passed else
            "HOLD: fixture-repair/provisioning/mandatory receipts retain actual pass/error/skip scope; no configured G5 completion")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 6
        cue["cascade"]["actual_results"].append("fixture-stage-summary.json")
        cue["cascade"]["next_actions"] = [
            "Run fresh full configured suite with pinned generated fixtures and explicit capability ledger",
            "Qualify actual-recipient HTTP/tools/cancel/default/rollback scope; keep default off and prior negatives intact"]
        registry["feedback"].append({
            "id": "CASCADE-FB-011", "to": "Dory", "kind": "strict_test_fixture_repairs_and_provisioning",
            "evidence": ["fixture-repair-results.json"] + [r["evidence"] for r in receipts],
            "finding": "All28 targeted OMP/path/stand-in-server tests pass with hostile OMP environment after test-only fixes; prior failures remain immutable. Provisioning setup failures/costs are retained rather than hidden.",
            "G5": "HOLD until required configured scope actually passes"})
    full_admission_path = OUT / "full-regression-preflight-v2.json"
    if full_admission_path.exists():
        admission = json.loads(full_admission_path.read_text())
        registry["configured_full_CPU_admission"] = {
            "id": admission["experiment"], "source_commit": admission["source_commit"],
            "admitted": admission["complete"], "native_inventory_entries": len(admission["C_inventory"]),
            "evidence": ["full-regression-plan.json", "full-regression-plan-v2.json",
                         "full-regression-preflight.json", "full-regression-preflight-v2.json"],
            "original_OS_dry_run_failure_preserved": True,
            "scope": "Full configured Windows CPU C/Python inventory, canonical pinned fixtures, explicit skip ledger; admission is not regression success",
            "GPU_jobs": 0, "G5": "HOLD"}
        registry["recipient_HTTP_audit_proposal"] = {
            "id": "CASCADE-Q36-G5-HTTP-PROPOSAL-001",
            "evidence": "recipient-http-audit-proposal.json",
            "status": "disabled until configured receipt evaluated and separate GPU release",
            "GPU_jobs_launched": 0, "measured_gain": None}
    full_summary_path = OUT / "full-regression-summary.json"
    if full_summary_path.exists():
        full = json.loads(full_summary_path.read_text())
        registry["configured_full_CPU_regression"] = {
            key: full[key] for key in
            ("id", "source_commit", "complete", "configured_successful",
             "C_inventory", "C_build_complete", "C_executed", "C_status_counts",
             "C_execution_complete", "Python_native_prerequisites_complete",
             "Python_discovery_complete", "Python_tests_run", "Python_status_counts",
             "Python_skip_classes", "mandatory_methods_not_passed", "G5", "remaining")}
        registry["configured_full_CPU_regression"]["evidence"] = [
            "full-regression-results.json", "full-regression-summary.json", "FULL_REGRESSION_RESULTS.md"]
        registry["evidence_cost"]["configured_full_CPU_regression"] = full["cost"]
        registry["procedure"]["gate_status"]["G5"] = full["G5"]
        registry["next_experiment"]["status"] = "CONFIGURED_FULL_CPU_RECEIPT_EVALUATED_ACTUAL_RECIPIENT_AUDIT_OPEN"
        registry["next_experiment"]["minimum_test"] = "Resolve recorded configured failures/mandatory gaps without waiving negatives, then separately release actual-recipient HTTP/tool/cancel/default/rollback audit"
        registry["feedback"].append({
            "id": "CASCADE-FB-012", "to": "Dory", "kind": "full_configured_CPU_receipt",
            "evidence": "full-regression-summary.json",
            "finding": "Fresh configured native/Python inventory and per-test skip/negative ledger retained; no admission/completion/skip is passed gain or promotion",
            "G5": full["G5"]})
        repair_path = OUT / "dependency-repair-results.json"
        if repair_path.exists():
            repair = json.loads(repair_path.read_text())
            registry["sampler_Make_dependency_repair"] = {
                "id": repair["experiment"], "source_commit": repair["source_commit"],
                "complete": repair["complete"], "dependency_checks": repair["dependency_checks"],
                "evidence": ["dependency-repair-plan.json", "dependency-repair-results.json"],
                "old_full_suite_failure_waived": False, "G5": "HOLD"}
            registry["evidence_cost"]["sampler_Make_dependency_repair"] = {"wall_s": repair["wall_s"], "GPU_jobs": 0}
        cache_path = OUT / "full-regression-cache-inventory.json"
        if cache_path.exists():
            cache = json.loads(cache_path.read_text())
            registry["configured_C_cache"] = {
                "evidence": cache_path.name, "available_entries": cache["available_entries"],
                "configured_entries": cache["configured_entries"], "scope": cache["scope"],
                "passed_credit": False, "reuse_gate": cache["reuse_gate"]}
        registry["next_experiment"]["minimum_test"] = "Pin a vocabulary-appropriate prefix-store fixture and discriminate remaining OLMOE/Make/Vulkan inspection failures. Separately freeze any identity-verified C-cache continuation; do not rebuild completed artifacts or repeat the full suite blindly. Actual-recipient audit stays disabled pending evaluation/release."
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 7
        cue["cascade"]["actual_results"].append("full-regression-summary.json")
        cue["cascade"]["next_actions"] = [
            "Resolve fixture-geometry and remaining Make inspection gaps with smallest source/configuration tests",
            "Use hash-verified cached C artifacts only under separately frozen continuation; no full-suite success or actual-recipient audit credit yet"]
    targeted_path = OUT / "targeted-stage-summary.json"
    if targeted_path.exists():
        stage = json.loads(targeted_path.read_text())
        registry["targeted_fixture_and_configuration"] = {
            "id": stage["id"], "evidence": ["targeted-discrimination-plan.json",
                "targeted-discrimination-results.json", "prefix-fixture-binding-plan.json",
                "prefix-fixture-binding-results.json", "targeted-stage-summary.json", "TARGETED_STAGE_RESULTS.md"],
            "unmodified_prefix_store": stage["unmodified_prefix_store"],
            "fixture_binding": stage["fixture_binding"], "focused_probes": stage["focused_probes"],
            "interpretation": stage["interpretation"], "old_negatives_waived": False, "G5": "HOLD"}
        registry["C_cache_continuation_admission"] = {
            "evidence": ["C-cache-continuation-plan.json", "C-cache-preflight.json",
                         "C-cache-invalidation-diagnostic.json", "C-cache-continuation-plan-v2.json",
                         "C-cache-preflight-v2.json"],
            **stage["C_admission"], "native_passed_credit": False, "G5": "HOLD"}
        registry["evidence_cost"]["targeted_fixture_discrimination"] = {
            "wall_s": stage["unmodified_prefix_store"]["wall_s"], "GPU_jobs": 0}
        registry["evidence_cost"]["prefix_fixture_binding"] = {
            "wall_s": stage["fixture_binding"]["wall_s"], "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "TARGETED_PREFIX_VALIDATED_C_CONTINUATION_OPEN_AUDIT_HELD"
        registry["next_experiment"]["minimum_test"] = "Evaluate frozen cache-preserving native continuation. Retain original all-target Make/Vulkan failures despite focused non-reproduction; separately configure128 and320 Python fixtures before any full requalification. Recipient GPU audit remains disabled."
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 8
        cue["cascade"]["actual_results"].append("targeted-stage-summary.json")
        cue["cascade"]["next_actions"] = [
            "Evaluate exact-source native C continuation and explicit duplicate/skip ledger",
            "Retain unresolved full-suite inspection negatives; bind fixture geometries separately before fresh Python qualification",
            "No actual-recipient audit, other-model gain or G5 credit from targeted fixture/probe evidence"]
        registry["feedback"].append({
            "id": "CASCADE-FB-013", "to": "Dory", "kind": "prefix320_fixture_and_cache_admission",
            "evidence": "targeted-stage-summary.json", "finding": stage["interpretation"],
            "G5": "HOLD; admission is not C execution"})
    continuation_path = OUT / "C-continuation-summary.json"
    if continuation_path.exists():
        continuation = json.loads(continuation_path.read_text())
        registry["native_C_continuation"] = continuation
        registry["evidence_cost"]["native_C_continuation"] = {
            "wall_s": continuation["wall_s"], "GPU_jobs": 0}
        registry["procedure"]["gate_status"]["G5"] = continuation["G5"]
        registry["next_experiment"]["status"] = "NATIVE_C_RECEIPT_EVALUATED_PYTHON_AND_RECIPIENT_AUDIT_OPEN"
        registry["next_experiment"]["minimum_test"] = "Analyze V4 missing-provider object closure and freeze a matched link-only test before any repair/retry; retain native no-execution disposition and Python inspection negatives. No recipient audit release yet."
        audit_path = OUT / "C-continuation-build-failure-audit-v2.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            registry["native_C_link_failure_audit"] = {
                "id": audit["id"], "evidence": audit_path.name,
                "link_target": audit["link_target"], "undefined_symbols": audit["undefined_symbols"],
                "source_provider_map": audit["source_provider_map"],
                "V4_test_link_block_identical_to_integration_base": audit["V4_test_link_block_identical_to_integration_base"],
                "configuration_scope": audit["configuration_scope"],
                "supersedes_source_map": audit["supersedes_source_map"],
                "correction": audit["correction"],
                "inference": audit["inference"],
                "only_approved_cached_binary_changed": audit["only_approved_cached_binary_changed"],
                "post_failure_available_unique_entries": audit["post_failure_available_unique_entries"],
                "passed_credit": False}
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 10
        cue["cascade"]["actual_results"].append("C-continuation-summary.json")
        cue["cascade"]["next_actions"] = [
            "Matched V4 link-only closure discrimination before any further native build; no stubs/backend/LTO changes to force pass",
            "Preserve all original Python negatives and actual-recipient audit HOLD; no C execution/G5 promotion credit"]
        registry["feedback"].append({
            "id": "CASCADE-FB-014", "to": "Dory", "kind": "identity_gated_native_C_continuation",
            "evidence": "C-continuation-summary.json", "G5": continuation["G5"],
            "finding": "Native receipt and duplicate/skip/negative ledger retained; no earlier unsuccessful suite or recipient audit waived"})
        registry["feedback"].append({
            "id": "CASCADE-FB-015", "to": "Dory", "kind": "source_provider_map_correction",
            "evidence": "C-continuation-build-failure-audit-v2.json",
            "finding": "V1 mislabelled three hybrid functions; corrected to BLOCK_HYBRID from actual guard lines. All11 names now mapped to five absent direct-provider units; not transitive closure or a validated repair.",
            "G5": "HOLD; no runtime/build/execution change"})
    closure_path = OUT / "V4-symbol-closure-analysis.json"
    if closure_path.exists():
        closure = json.loads(closure_path.read_text())
        link_plan = json.loads((OUT / "V4-matched-link-plan.json").read_text())
        registry["V4_symbol_closure"] = {
            "id": closure["id"], "evidence": [closure_path.name, "V4-matched-link-plan.json",
                                           "V4_SYMBOL_CLOSURE.md"],
            "objects_inspected": len(closure["object_rows"]),
            "exact_existing_unresolved_project_symbols": closure["object_project_symbols_unresolved"],
            "source_frontier": closure["source_frontier"],
            "scope": closure["scope"], "plan_status": link_plan["status"],
            "source_admission": link_plan["source_admission"],
            "limits": link_plan["limits"], "new_compilations": 0, "new_links": 0,
            "passed_credit": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_symbol_closure"] = {
            "wall_s": closure["wall_s"], "GPU_jobs": 0, "compilations": 0, "links": 0}
        registry["next_experiment"]["status"] = "V4_LINK_PLAN_FROZEN_SOURCE_ADMISSION_HOLD"
        registry["next_experiment"]["minimum_test"] = (
            "Preprocess exact frozen V4 provider frontier to resolve layer export conflicts and inactive/header-local references. "
            "Only a conflict-free admitted subset may reach bounded object compilation and exact nm closure, then two matched private link arms; no full retry or recipient release.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 11
        cue["cascade"]["actual_results"].append(closure_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "NO_CHANGE for runtime/defaults; retain all prior negatives, partial G3 and recipient G5 HOLD"]
        registry["feedback"].append({
            "id": "CASCADE-FB-016", "to": "Dory", "kind": "V4_object_closure_and_conditional_link_plan",
            "evidence": closure_path.name,
            "finding": "18 cached object nm tables reproduce11 unresolved names. Transitive source frontier has10 provisional providers and3 potentially duplicated layer exports; not exact missing-object closure. Frozen conditional link test has no compilation/link execution credit.",
            "G5": "HOLD"})
    resident_path = OUT / "V4-resident-preprocess-evaluation.json"
    if resident_path.exists():
        resident = json.loads(resident_path.read_text())
        raw = json.loads((OUT / "V4-resident-preprocess-results.json").read_text())
        registry["V4_resident_preprocessing"] = {
            "id": resident["id"], "evidence": ["V4-resident-preprocess-plan.json",
                "V4-resident-preprocess-results.json", resident_path.name, "V4_RESIDENT_PREPROCESS.md"],
            "preprocessing_exit_code": resident["preprocessing_exit_code"],
            "strict_driver_complete": raw["complete"], "driver_error": raw["error"],
            "duplicate_names": [r["symbol"] for r in resident["duplicate_definitions"]],
            "prediction_revision": resident["prediction_revision"],
            "decision": resident["decision"], "minimal_repair_scope": resident["minimal_repair_scope"],
            "compilations": 0, "links": 0, "matched_link_arms_executed": 0,
            "old_negative_receipt_waived": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_resident_preprocessing"] = {
            "wall_s": raw["wall_s"], "preprocessing_wall_s_nested_not_additive": raw["steps"][0]["wall_s"],
            "preprocessing_commands": 1, "compilations": 0, "links": 0, "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "RESIDENT_ADDITION_REJECTED_HELPER_SOURCE_AUTHORITY_OPEN"
        registry["next_experiment"]["minimum_test"] = (
            "Locate authoritative amalgamation/source-edit route, then freeze an unchanged-body two-accessor helper split with exact export, behavior and resident-ownership checks. "
            "No implementation/build release yet; nine other missing symbols remain, no full-C retry or recipient audit.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 12
        cue["cascade"]["actual_results"].append(resident_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Preserve successful -E command separately from strict three-versus-five prediction HOLD; no runtime/default changes"]
        registry["feedback"].append({
            "id": "CASCADE-FB-017", "to": "Dory", "kind": "resident_provider_preprocessing_stop",
            "evidence": resident_path.name,
            "finding": "One captured-child-flags -E command exits0; five layer conflicts survive versus predicted three. Raw strict driver assertion HOLD retained, saved-output read-only evaluation confirms; zero compilations/links. Reject whole resident addition; two-real-accessor helper split only scoped, nine other names unresolved.",
            "G5": "HOLD"})
    authority_path = OUT / "V4-source-authority.json"
    if authority_path.exists():
        authority = json.loads(authority_path.read_text())
        helper_plan = json.loads((OUT / "V4-helper-qualification-plan.json").read_text())
        registry["V4_helper_qualification_freeze"] = {
            "id": helper_plan["id"], "evidence": [authority_path.name, "V4-helper-qualification-plan.json",
                                                "V4_HELPER_QUALIFICATION.md"],
            "source_route": authority["decision"], "source_route_boundary": authority["boundary"],
            "plan_status": helper_plan["status"], "limits": helper_plan["limits"],
            "remaining_original_unresolved_names": helper_plan["nine_separate_original_unresolved_names"],
            "native_source_changes": 0, "native_commands_executed": 0,
            "passed_credit": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_source_authority"] = {
            "wall_s": authority["wall_s"], "GPU_jobs": 0, "compilations": 0, "links": 0}
        registry["next_experiment"]["status"] = "HELPER_SOURCE_ROUTE_RESOLVED_QUALIFICATION_FROZEN"
        registry["next_experiment"]["minimum_test"] = (
            "Prototype unchanged-body two-accessor shared region and test-only Make wiring in private sealed copy, then execute only frozen helper qualification after source gates. "
            "Preserve resident exports/production lists; nine other missing names, original negatives and recipient audit remain open.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 13
        cue["cascade"]["actual_results"].append(authority_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "No implementation or native result from source-route/plan freeze; no G5/default/installation claim"]
        registry["feedback"].append({
            "id": "CASCADE-FB-018", "to": "Dory", "kind": "repository_source_authority_and_helper_plan",
            "evidence": authority_path.name,
            "finding": "Docs/direct compile rules/direct Git edits support checked-in amalgamation maintenance; generator unrecovered, .units metadata and production target list untouched. Two-accessor literal/body/symbol/behavior/resident-ownership qualification frozen only, no native implementation/commands.",
            "G5": "HOLD"})
    helper_summary_path = OUT / "V4-helper-summary.json"
    if helper_summary_path.exists():
        helper_summary = json.loads(helper_summary_path.read_text())
        registry["V4_private_helper_qualification"] = {
            **helper_summary,
            "evidence": ["V4-helper-qualification-results.json", "V4-helper-continuation-plan.json",
                         "V4-helper-continuation-results.json", helper_summary_path.name,
                         "V4-helper-private-candidate.patch", "V4_HELPER_RESULTS.md"]}
        registry["evidence_cost"]["V4_private_helper_qualification"] = {
            "initial_executor_wall_s": helper_summary["initial_executor_wall_s"],
            "continuation_executor_wall_s": helper_summary["continuation_executor_wall_s"],
            "sum_nonoverlapping_executor_wall_s": helper_summary["sum_nonoverlapping_executor_wall_s"],
            "scope": helper_summary["cost_scope"], "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "PRIVATE_HELPER_QUALIFIED_NINE_DEPENDENCIES_OPEN"
        registry["next_experiment"]["minimum_test"] = (
            "Review private two-accessor proposal, then source-partition nine remaining engine/hybrid/head/indexer dependencies "
            "and freeze the smallest decision-changing test before any integration or full-link retry. G5/recipient release remains HOLD.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 14
        cue["cascade"]["actual_results"].append(helper_summary_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Preserve original checker HOLD; helper scope earns no native-regression, full-link, model gain or default/installation credit"]
        registry["feedback"].append({
            "id": "CASCADE-FB-019", "to": "Dory", "kind": "private_real_accessor_helper_qualification",
            "evidence": helper_summary_path.name,
            "finding": "Private helper nm exports exactly two project names/no project undefineds;12967 CPU checks and child fake-Make1/1/2/3 pass. Resident preprocessed ownership preserved. Original split-line-static checker HOLD retained; separate unused-stage continuation repeats no preprocessing. Private proposal only; nine names remain.",
            "G5": "HOLD"})
    partition_path = OUT / "V4-remaining-partition.json"
    if partition_path.exists():
        partition = json.loads(partition_path.read_text())
        head_plan = json.loads((OUT / "V4-head-cache-closure-plan.json").read_text())
        registry["V4_remaining_review_partition"] = {
            "id": partition["id"], "evidence": [partition_path.name, "V4-head-cache-closure-plan.json",
                                              "V4_REVIEW_PARTITION.md"],
            "review_disposition": partition["review_disposition"],
            "review_findings": partition["review_findings"],
            "partition": [{key: row[key] for key in ("group", "unit", "original_missing_names")}
                          for row in partition["partition"]],
            "head_cache_prediction": partition["head_cache_prediction"],
            "ranked_options": partition["ranked_options"],
            "next_plan_status": head_plan["status"], "next_limits": head_plan["limits"],
            "native_commands": 0, "integrated": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_review_partition"] = {
            "wall_s": partition["wall_s"], "native_commands": 0, "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "HELPER_INTEGRATION_HELD_HEAD_CACHE_OBJECT_PLAN_FROZEN"
        registry["next_experiment"]["minimum_test"] = (
            "Execute frozen single unchanged HEAD_CACHE compile/nm closure test against sealed ST; no links or native runs. "
            "Before helper integration, resolve fixture gate/reference-producer and shared scratch-target prerequisite findings plus resident compile boundary.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 15
        cue["cascade"]["actual_results"].append(partition_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Keep nine-name partition and predicted eight-name union distinct from measured full-link/model/regression coverage"]
        registry["feedback"].append({
            "id": "CASCADE-FB-020", "to": "Dory", "kind": "private_helper_review_and_nine_dependency_partition",
            "evidence": partition_path.name,
            "finding": "Helper proof retained but integration HOLD: reference fixture lacks normal Make gate; scratch consumer does not build newly shared helper. Nine names partition6 hybrid/1 head/1 indexer/1 engine. Unchanged HEAD_CACHE/ST object closure is lowest-cost next test, frozen one compile/nm only, not executed.",
            "G5": "HOLD"})
    head_result_path = OUT / "V4-head-cache-closure-results.json"
    if head_result_path.exists():
        head_result = json.loads(head_result_path.read_text())
        assert head_result["complete"], "Evaluate stopped head receipt before publishing a closed frontier"
        registry["V4_head_cache_object_closure"] = {
            "id": head_result["id"], "evidence": [head_result_path.name, "V4_HEAD_CACHE_RESULTS.md"],
            "complete": head_result["complete"], "decision": head_result.get("decision"),
            "project_definitions": head_result.get("project_definitions"),
            "project_undefined": head_result.get("project_undefined"),
            "sealed_providers": head_result.get("project_undefined_sealed_providers"),
            "remaining_original_unresolved_symbol_union": head_result.get("recomputed_original_unresolved_after_object_union"),
            "object_sha256": head_result.get("object_sha256"), "depfile_sha256": head_result.get("depfile_sha256"),
            "scope": head_result.get("scope"), "native_regression_execution_credit": 0,
            "links": 0, "native_runs": 0, "integrated": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_head_cache_object_closure"] = {
            "wall_s": head_result["wall_s"], "compilations": head_result["compile_commands"],
            "nm_inspections": head_result["nm_commands"], "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "HEAD_CACHE_OBJECT_CLOSED_EIGHT_SYMBOLS_OPEN"
        registry["next_experiment"]["minimum_test"] = (
            "Scope the null-safe engine-config accessor split with unchanged-body/ownership proof before another bounded test; "
            "track six hybrid-state names and opaque indexer separately, preserve new head object seals. Helper integration blockers and G5/recipient HOLD remain.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 16
        cue["cascade"]["actual_results"].append(head_result_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Object-symbol closure is not an actual link, head-cache I/O/lifecycle, native regression or model gain"]
        registry["feedback"].append({
            "id": "CASCADE-FB-021", "to": "Dory", "kind": "unchanged_head_cache_object_closure",
            "evidence": head_result_path.name,
            "finding": "One unchanged-source compile and one nm pass:5 project exports,3 project undefined names supplied by sealed ST, no export collisions. Recomputed union leaves8 original names;0 links/native runs/integration/full-regression retry. Prior negatives and helper wiring/codegen blockers remain.",
            "G5": "HOLD"})
    engine_scope_path = OUT / "V4-engine-config-scope.json"
    if engine_scope_path.exists():
        engine_scope = json.loads(engine_scope_path.read_text())
        engine_plan = json.loads((OUT / "V4-engine-config-qualification-plan.json").read_text())
        registry["V4_engine_config_qualification_freeze"] = {
            "id": engine_plan["id"], "evidence": [engine_scope_path.name,
                "V4-engine-config-qualification-plan.json", "V4_ENGINE_CONFIG_QUALIFICATION.md"],
            "plan_status": engine_plan["status"], "owner": engine_scope["owner"],
            "original_accessor_sha256": engine_scope["original_accessor"]["definition_sha256"],
            "separate_open_groups": engine_scope["separate_open_groups"],
            "predicted_original_symbol_union_if_helper_passes": engine_plan["predicted_original_symbol_union_if_helper_passes"],
            "predictions_are_measured_results": False,
            "limits": engine_plan["limits"], "native_commands": 0,
            "native_source_changes": 0, "integrated": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_engine_config_scope_freeze"] = {
            "wall_s": engine_scope["wall_s"], "native_commands": 0, "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "ENGINE_CONFIG_QUALIFICATION_FROZEN_EIGHT_OBSERVED_NAMES"
        registry["next_experiment"]["minimum_test"] = (
            "Implement and qualify only frozen private unchanged engine-config accessor packaging: real header layout, "
            "baseline/candidate RUNTIME object ownership, one-symbol helper and CPU identity/non-mutation oracle. "
            "No Make integration or full link; six hybrid-state names and opaque indexer remain separate.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 17
        cue["cascade"]["actual_results"].append(engine_scope_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Eight observed unresolved names remain; seven-name remainder is conditional prediction only, not G5/model/default credit"]
        registry["feedback"].append({
            "id": "CASCADE-FB-022", "to": "Dory", "kind": "engine_config_accessor_scope_and_qualification_freeze",
            "evidence": engine_scope_path.name,
            "finding": "Real null-safe config pointer body and RUNTIME ownership pinned. Private unchanged-body/helper trial frozen with real owner objects and CPU pointer/non-mutation checks; headers/Make/layout unchanged. Not implemented/executed. Eight observed names remain, six hybrid plus opaque indexer separately tracked and seven-name remainder only conditional.",
            "G5": "HOLD"})
    engine_summary_path = OUT / "V4-engine-config-summary.json"
    if engine_summary_path.exists():
        engine_summary = json.loads(engine_summary_path.read_text())
        engine_result = json.loads((OUT / "V4-engine-config-qualification-results.json").read_text())
        assert engine_result["complete"], "Do not credit an incomplete accessor trial"
        registry["V4_private_engine_config_qualification"] = {
            **engine_summary,
            "evidence": ["V4-engine-config-qualification-results.json", engine_summary_path.name,
                         "V4-engine-config-private-candidate.patch", "V4_ENGINE_CONFIG_RESULTS.md"]}
        registry["evidence_cost"]["V4_private_engine_config_qualification"] = {
            "executor_wall_s": engine_summary["executor_wall_s"],
            "compilations": engine_summary["compile_commands"],
            "preprocess_commands": engine_summary["preprocess_commands"],
            "nm_inspections": engine_summary["nm_commands"], "helper_runs": 1,
            "GPU_jobs": 0, "scope": engine_summary["cost_scope"]}
        registry["next_experiment"]["status"] = "ENGINE_CONFIG_PRIVATE_QUALIFIED_SEVEN_SYMBOLS_OPEN"
        registry["next_experiment"]["minimum_test"] = (
            "Scope six real hybrid selector/counter symbols with one storage owner, exact cached environment semantics, auto setter and feature branches; "
            "freeze a bounded private qualification before edits. Opaque indexer remains separate; preserve all helper integration blockers and no full-link/regression release.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 18
        cue["cascade"]["actual_results"].append(engine_summary_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Seven-name object union is not a full link, native regression, cross-model gain or G5/default/installation credit"]
        registry["feedback"].append({
            "id": "CASCADE-FB-023", "to": "Dory", "kind": "private_engine_config_owner_and_behavior_qualification",
            "evidence": engine_summary_path.name,
            "finding": "Private unchanged accessor passes actual original/candidate RUNTIME symbol ownership and all25 undefined names equality, one helper export/zero undefineds,718 CPU pointer/non-mutation checks.10.49s executor, no retries/integration/full link. Recomputed union7 names; six hybrid and opaque indexer separate.",
            "G5": "HOLD"})
    hybrid_scope_path = OUT / "V4-hybrid-state-scope.json"
    if hybrid_scope_path.exists():
        hybrid_scope = json.loads(hybrid_scope_path.read_text())
        hybrid_plan = json.loads((OUT / "V4-hybrid-state-qualification-plan.json").read_text())
        registry["V4_hybrid_state_qualification_freeze"] = {
            "id": hybrid_plan["id"], "evidence": [hybrid_scope_path.name,
                "V4-hybrid-state-qualification-plan.json", "V4_HYBRID_STATE_QUALIFICATION.md"],
            "plan_status": hybrid_plan["status"], "owner": hybrid_scope["owner"],
            "six_original_names": hybrid_scope["six_original_unresolved_names"],
            "complete_functions": hybrid_scope["required_complete_helper_functions"],
            "external_storage": hybrid_scope["required_external_storage"],
            "cache_semantics": hybrid_scope["cache_semantics"],
            "opaque_indexer_separate": hybrid_scope["opaque_indexer_separate"],
            "currently_measured_original_union": hybrid_plan["currently_measured_original_unresolved_union"],
            "conditional_prediction": hybrid_plan["prediction_if_all_gates_pass"],
            "limits": hybrid_plan["limits"], "native_commands": 0,
            "integrated": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_hybrid_state_scope_freeze"] = {
            "wall_s": hybrid_scope["wall_s"], "native_commands": 0, "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "HYBRID_STATE_QUALIFICATION_FROZEN_SEVEN_OBSERVED_NAMES"
        registry["next_experiment"]["minimum_test"] = (
            "Implement only frozen private complete hybrid selector/storage move, preserve actual BLOCK_HYBRID ownership, "
            "qualify full-rank feature visibility and 24 fresh-process cached-env/auto/cross-TU storage oracles. "
            "No Make integration/full link; opaque indexer and prior integration/G5 blockers stay separate.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 19
        cue["cascade"]["actual_results"].append(hybrid_scope_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Seven measured union names remain; one-name remainder is conditional only, no native execution or gain from this freeze"]
        registry["feedback"].append({
            "id": "CASCADE-FB-024", "to": "Dory", "kind": "hybrid_selector_storage_scope_freeze",
            "evidence": hybrid_scope_path.name,
            "finding": "Six missing names expand to four real functions/six external objects plus private auto/caches. Full ownership and exact atoi/cache/raw-auto/feature semantics pinned. Private 2x2 branch+24 fresh-process/observer-TU qualification frozen, not implemented/executed; opaque indexer separate, seven measured names unchanged.",
            "G5": "HOLD"})
    hybrid_summary_path = OUT / "V4-hybrid-state-summary.json"
    if hybrid_summary_path.exists():
        hybrid_summary = json.loads(hybrid_summary_path.read_text())
        hybrid_result = json.loads((OUT / "V4-hybrid-state-qualification-results.json").read_text())
        assert hybrid_result["complete"], "Do not credit an incomplete hybrid trial"
        registry["V4_private_hybrid_state_qualification"] = {
            **hybrid_summary,
            "evidence": ["V4-hybrid-state-qualification-results.json", hybrid_summary_path.name,
                         "V4-hybrid-state-private-candidate.patch", "V4_HYBRID_STATE_RESULTS.md"]}
        registry["evidence_cost"]["V4_private_hybrid_state_qualification"] = {
            "executor_wall_s": hybrid_summary["executor_wall_s"],
            "compilations": hybrid_summary["compile_commands"],
            "preprocess_commands": hybrid_summary["preprocess_commands"],
            "nm_inspections": hybrid_summary["nm_commands"],
            "fresh_process_cases": hybrid_summary["fresh_process_cases"],
            "GPU_jobs": 0, "scope": hybrid_summary["cost_scope"]}
        registry["next_experiment"]["status"] = "HYBRID_PRIVATE_QUALIFIED_OPAQUE_INDEXER_ONLY_UNION"
        registry["next_experiment"]["minimum_test"] = (
            "Scope actual opaque indexer structure and macro-renamed snapshot ownership without guessed/copied layout; "
            "freeze the smallest safe accessor/whole-unit closure discriminator before any edit. "
            "Reuse qualified artifacts; no full link or integration until prior fixture/scratch/resident-codegen blockers are addressed.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 20
        cue["cascade"]["actual_results"].append(hybrid_summary_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "One original project-symbol union name is not an actual full link, regression, model gain or G5/default/installation result"]
        registry["feedback"].append({
            "id": "CASCADE-FB-025", "to": "Dory", "kind": "private_real_hybrid_state_qualification",
            "evidence": hybrid_summary_path.name,
            "finding": "Private complete group passes actual owner names/kinds/all69 undefined names, 2x2 visibility,24 fresh-process/10416 cached-env/auto/cross-TU checks.14.77s executor, no retries/integration/full link; only opaque indexer remains in original project symbol union.",
            "G5": "HOLD"})
    indexer_scope_path = OUT / "V4-indexer-scope.json"
    if indexer_scope_path.exists():
        indexer_scope = json.loads(indexer_scope_path.read_text())
        indexer_plan = json.loads((OUT / "V4-indexer-closure-plan.json").read_text())
        registry["V4_indexer_scope_freeze"] = {
            "id": indexer_plan["id"], "evidence": [indexer_scope_path.name,
                "V4-indexer-closure-plan.json", "V4_INDEXER_SCOPE.md"],
            "plan_status": indexer_plan["status"],
            "live_layout_fields": indexer_scope["actual_live_layout"]["field_count"],
            "snapshot_layout_fields": indexer_scope["actual_snapshot_layout"]["field_count"],
            "same_prefix_does_not_prove_ABI_equivalence": True,
            "snapshot_macro_aliases": indexer_scope["snapshot_macro_aliases"],
            "decision": indexer_scope["decision"],
            "lexical_companion_calls": indexer_scope["lexical_companion_calls"],
            "predictions": indexer_plan["predictions"], "limits": indexer_plan["limits"],
            "native_commands": 0, "integrated": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_indexer_scope_freeze"] = {
            "wall_s": indexer_scope["wall_s"], "native_commands": 0, "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "INDEXER_UNCHANGED_UNIT_CONDITIONAL_COMPRESSOR_PLAN_FROZEN"
        registry["next_experiment"]["minimum_test"] = (
            "Execute frozen unchanged INDEXER compile/nm; admit unchanged COMPRESSOR only if measured uncovered names are within its frozen exports. "
            "No other provider, layout/header/source edit, snapshot alias substitution, link or regression retry.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 21
        cue["cascade"]["actual_results"].append(indexer_scope_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "One observed project-symbol name remains; empty union is conditional only and never full-link/model/G5 credit"]
        registry["feedback"].append({
            "id": "CASCADE-FB-026", "to": "Dory", "kind": "actual_indexer_layout_alias_scope",
            "evidence": indexer_scope_path.name,
            "finding": "Actual live10-field/snapshot7-field private definitions differ; snapshot getter renamed. No guessed layout or merge. Freeze unchanged INDEXER then at most one measured-dependency-admitted COMPRESSOR compile/nm,80s cap, no native commands executed; empty union only predicted.",
            "G5": "HOLD"})
    indexer_evaluation_path = OUT / "V4-indexer-closure-evaluation.json"
    if indexer_evaluation_path.exists():
        indexer_evaluation = json.loads(indexer_evaluation_path.read_text())
        indexer_result = json.loads((OUT / "V4-indexer-closure-results.json").read_text())
        assert not indexer_result["complete"] and not indexer_evaluation["old_negative_waived"]
        registry["V4_indexer_stopped_trial"] = {
            "id": indexer_evaluation["id"], "evidence": ["V4-indexer-closure-results.json",
                indexer_evaluation_path.name, "V4_INDEXER_RESULTS.md"],
            "raw_complete": False, "raw_error": indexer_result["error"],
            "frozen_export_gate": indexer_evaluation["frozen_export_gate"],
            "expected_exports": indexer_evaluation["expected_project_export_count"],
            "actual_exports": indexer_evaluation["actual_project_export_count"],
            "missing_predicted_export": indexer_evaluation["missing_predicted_export"],
            "diagnosis": indexer_evaluation["diagnosis"],
            "measured_new_dependencies": indexer_evaluation["measured_new_indexer_project_dependencies"],
            "prior_qualified_union_retained": indexer_evaluation["prior_qualified_project_union_retained"],
            "candidate_partial_union_not_qualified": indexer_evaluation["candidate_partial_project_union_not_qualified"],
            "companion_admitted": False, "companion_compiled": False,
            "object_sha256": indexer_evaluation["object_sha256"],
            "depfile_sha256": indexer_evaluation["depfile_sha256"],
            "old_negative_waived": False, "integrated": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_indexer_stopped_trial"] = {
            "wall_s": indexer_result["wall_s"], "compilations": indexer_result["compile_commands"],
            "nm_inspections": indexer_result["nm_commands"], "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "INDEXER_EXPORT_ORACLE_HOLD_COMPRESSOR_NOT_ADMITTED"
        registry["next_experiment"]["minimum_test"] = (
            "Use full recorded Vulkan guard to review corrected 11-export oracle, then freeze distinct unused-stage continuation "
            "reusing sealed INDEXER object/nm with no rebuild. No COMPRESSOR command or link released by read-only evaluation.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 22
        cue["cascade"]["actual_results"].extend(["V4-indexer-closure-results.json", indexer_evaluation_path.name])
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Retain failed 12-versus-11 prediction and all G5 gaps; measured six-dependency candidate union is not admitted or empty"]
        registry["feedback"].append({
            "id": "CASCADE-FB-027", "to": "Dory", "kind": "indexer_export_prediction_hold",
            "evidence": indexer_evaluation_path.name,
            "finding": "One unchanged compile/nm exits0 but export gate HOLD:11 vs predicted12, set_count is Vulkan-only alongside reserve. Raw failure preserved; COMPRESSOR not admitted/compiled. Read-only saved-symbol evaluation finds six whitelisted compressor needs, no retry or full/empty-union credit.",
            "G5": "HOLD"})
    indexer_continuation_summary_path = OUT / "V4-indexer-continuation-summary.json"
    if indexer_continuation_summary_path.exists():
        continuation_summary = json.loads(indexer_continuation_summary_path.read_text())
        continuation_result = json.loads((OUT / "V4-indexer-continuation-results.json").read_text())
        assert continuation_result["complete"] and continuation_result["raw_negative_unchanged"]
        registry["V4_indexer_unused_stage_closure"] = {
            **continuation_summary,
            "evidence": ["V4-indexer-continuation-plan.json", "V4-indexer-continuation-results.json",
                         indexer_continuation_summary_path.name, "V4_INDEXER_CONTINUATION_RESULTS.md"]}
        registry["evidence_cost"]["V4_indexer_unused_stage_closure"] = {
            "executor_wall_s": continuation_summary["continuation_executor_wall_s"],
            "compilations": continuation_summary["new_compile_commands"],
            "nm_inspections": continuation_summary["new_nm_commands"],
            "indexer_rebuilds": 0, "indexer_nm_reruns": 0, "GPU_jobs": 0,
            "scope": continuation_summary["cost_scope"]}
        registry["next_experiment"]["status"] = "PROJECT_SYMBOL_UNION_CLOSED_ACTUAL_LINK_UNQUALIFIED"
        registry["next_experiment"]["minimum_test"] = (
            "Freeze exact-object matched private original-versus-provider link-only experiment, with one shared test object "
            "and no provider rebuilds. No native execution/integration or full-regression release; prior wiring/codegen/snapshot/Python/G3/recipient gaps remain.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 23
        cue["cascade"]["actual_results"].append(indexer_continuation_summary_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Original export-prediction HOLD stays immutable; empty project union is not actual link/regression/model/default/G5 credit"]
        registry["feedback"].append({
            "id": "CASCADE-FB-028", "to": "Dory", "kind": "guard_corrected_unused_compressor_stage",
            "evidence": indexer_continuation_summary_path.name,
            "finding": "New source-derived11-export admission preserves old12-versus11 failure and reuses sealed INDEXER/nm. One COMPRESSOR compile/nm qualifies8 exports, empty recomputed project union, zero INDEXER replay.16.28s executor; no links/native/GPU/integration/full regression.",
            "G5": "HOLD"})
    exact_link_path = OUT / "V4-exact-object-link-plan.json"
    if exact_link_path.exists():
        exact_link = json.loads(exact_link_path.read_text())
        registry["V4_exact_object_matched_link_freeze"] = {
            "id": exact_link["id"], "status": exact_link["status"],
            "evidence": [exact_link_path.name, "V4_EXACT_OBJECT_LINK_PLAN.md"],
            "original_objects": exact_link["original_objects"],
            "provider_objects": exact_link["provider_objects"],
            "input_count_verified": exact_link["input_count_verified"],
            "limits": exact_link["limits"],
            "predictions_are_measured_results": False,
            "evidence_test_negative": "Initial118-test discovery had1 faulty worktree-versus-sealed byte-hash comparison; LF/CRLF diagnosis and test correction retained in V4_EXACT_OBJECT_LINK_PLAN.md. Plan/exact-byte admission unchanged.",
            "native_commands_this_freeze": 0, "integrated": False,
            "old_negative_waived": False, "G5": "HOLD"}
        registry["evidence_cost"]["V4_exact_object_link_freeze"] = {
            "wall_s": exact_link["freeze_wall_s"], "native_commands": 0, "GPU_jobs": 0}
        registry["next_experiment"]["status"] = "EXACT_OBJECT_MATCHED_LINK_PLAN_FROZEN_NOT_EXECUTED"
        registry["next_experiment"]["minimum_test"] = (
            "Execute frozen exact-object matched private links: one shared test compile/nm, A original18 exact eleven-name failure "
            "then B plus six sealed providers. No provider rebuild/native execution/full regression; any drift or mismatch stops.")
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 24
        cue["cascade"]["actual_results"].append(exact_link_path.name)
        cue["cascade"]["next_actions"] = [registry["next_experiment"]["minimum_test"],
            "Actual link success remains predicted; empty object union is not runtime/integration/G5 qualification"]
        registry["feedback"].append({
            "id": "CASCADE-FB-029", "to": "Dory", "kind": "exact_object_matched_link_freeze",
            "evidence": exact_link_path.name,
            "finding": "Freeze only:616 inputs and24 sealed objects checked; one unchanged common test compile/nm, A original18 expected11 missing names gates B plus6 existing providers.125s total;0 provider rebuild/preprocess/native/GPU/full regression/retries. No native command or actual link result this freeze; all negative receipts retained.",
            "G5": "HOLD"})
    exact_link_summary_path = OUT / "V4-exact-object-link-summary.json"
    if exact_link_summary_path.exists():
        exact_link_summary = json.loads(exact_link_summary_path.read_text())
        assert exact_link_summary["A_exit_code"] == 1 and exact_link_summary["B_exit_code"] == 0
        assert exact_link_summary["old_negatives_unchanged"]
        registry["V4_exact_object_matched_link_results"] = {
            **exact_link_summary,
            "evidence": ["V4-exact-object-link-results.json", exact_link_summary_path.name,
                         "V4_EXACT_OBJECT_LINK_RESULTS.md"]}
        registry["evidence_cost"]["V4_exact_object_matched_links"] = {
            "executor_wall_s": exact_link_summary["executor_wall_s"],
            "test_compilations": 1, "nm_commands": 1, "links": 2,
            "provider_rebuilds": 0, "native_runs": 0, "GPU_jobs": 0,
            "cost_scope": exact_link_summary["cost_scope"]}
        registry["next_experiment"]["status"] = "PRIVATE_MATCHED_LINK_PASS_RUNTIME_UNQUALIFIED"
        registry["next_experiment"]["minimum_test"] = exact_link_summary["next"]
        cue = next(c for c in registry["cues"] if c["id"] == "DORY-M03")
        cue["version"] = 25
        cue["cascade"]["actual_results"].append(exact_link_summary_path.name)
        cue["cascade"]["next_actions"] = [exact_link_summary["next"],
            "Matched link PASS only; native inventory execution0 and integration/runtime/G3/model/recipient G5 remain unqualified"]
        registry["feedback"].append({
            "id": "CASCADE-FB-030", "to": "Dory", "kind": "private_matched_actual_link_pass",
            "evidence": exact_link_summary_path.name,
            "finding": "One shared test compile/nm, A exact11-name failure exits1 then B plus6 sealed providers exits0/valid AMD64 PE.4.447s executor,0 provider rebuild/native/GPU/full regression/integration. All24 objects/616 inputs/frozen evidence unchanged; original negatives retained. Actual private link only, not runtime/G5.",
            "G5": "HOLD"})
    donor["cascade"] = registry
    target = ROOT / source_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(donor, indent=2) + "\n")
    print(f"Adapted {len(cues)} immutable donor cues; preserved {len(source_bytes)} original bytes")


if __name__ == "__main__":
    main()
