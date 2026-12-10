# C30e E1 — consolidated acceptance ledger

## Current disposition — 2026-12-11

**R2/R3a V3 recovery finalized: 10 valid arms, 32 equal comparisons.**
The [actual recovery results and artifact bindings](C30E_E1_R2R3A_V3_RECOVERY_RESULTS_20261210.json)
retain seven arms and add only Metal cold-on-2 and the two Metal warm hits.
All 19 comparisons due before ordinal 7 passed; the subsequent settlements
reached 23, 26 and 32. Each warm reader restored its backend's cold-on-1
object. The original Metal arm-6 verdict is still invalid in its historical
campaign; recovery uses the separately bound revalidation.

**The bounded P2 execution campaign is closed and accepted. No repetition of
its eight arms is authorized.** The accepted set is
two explicitly revalidated CPU imports plus six clean-host launches, not
eight new launches and not a promotion of either aborted campaign.

**Historical lifecycle investigation complete:** all eight backend lifecycle
properties resolved to verified dispositions with retained evidence bindings
across `5e166d77` → `1c511eb6` → `8ae111e2` for three source files. See
`C30E_E1_HISTORICAL_LIFECYCLE_INVESTIGATION.md` for the complete evidence record.

**Final E1 verdict: QUALIFIED WITHIN THE APPROVED ORDINARY PINNED CPU/METAL OBSERVATION PROFILE.**

No mandatory ordinary-profile engineering obligation remains unresolved. No
additional experiment is required. E2 is eligible for separately authorized
implementation; do not begin E2.

This section and the two linked reviews supersede all earlier *current-status*
and proposed-execution descriptions retained below:

- [Offline native correctness, candidate and C30d/privacy review](C30E_E1_OFFLINE_CLOSURE_REVIEW_20261210.md)
  (evidence IDs and per-operation applicability).
- [Finite remaining closure proposal](C30E_E1_REMAINING_CLOSURE_PROPOSAL_20261210.md)
  (questions, changes, minimum counts, criteria and explicit scope decisions).
- [Accepted P2 matrix and hashes](C30E_E1_CLEANHOST_20261210.md);
  [machine-readable offline audit binding](C30E_E1_OFFLINE_CLOSURE_20261210.json).
- [R1a/R1b execution binding](C30E_E1_R1_20261210.json): separately authorized
  2026-12-10 execution of the two model-free fixtures below (one each, both
  valid, zero model launches). No other proposal row is authorized by this.
- [R3b production privacy binding](C30E_E1_R3B_20261210.json): separately
  authorized 2026-12-10 egress corrections and model-free qualification
  (v1 harness failure preserved, v2 valid, v3 review-correction pass).
  That authorization did not include R2/R3a/R4.
- [R2/R3a readiness record](C30E_E1_R2R3A_READINESS_20261210.json):
  original preparation-only harness, diagnostic builds, model-free controls and
  ten validated target specifications (zero executed); retained as historical
  evidence.
- [R2/R3a review-correction readiness record](C30E_E1_R2R3A_READINESS_V2_20261210.json):
  six confirmed harness defects corrected (pre-launch gating, frozen relaxed
  pressure-aware contract, effective-execution evidence, mandatory accounting
  coverage/counts, immediate comparisons, ten-spec manifest binding), with
  model-free negative controls v11 valid and rebuilt isolated diagnostic
  binaries. Ten reviewed specs, zero executed. Execution remains unauthorized
  pending independent review.
- [R2/R3a authorized execution result](C30E_E1_R2R3A_RESULTS_20261210.json):
  execution of the ten reviewed specs was separately authorized and stopped
  at the first mandatory gate failure (arm 0, cpu cold_off: effective
  execution evidence `cold_prefill_accounting_missing`); campaign aborted,
  no retries/repairs, remaining nine arms not executed, not finalized.
  E1 remains unqualified pending independent review. The CPU-specific
  applicability defect was then corrected (Metal requirements unchanged),
  the retained arm revalidated offline, and a recovery proposal prepared —
  see the [R2/R3a recovery proposal](C30E_E1_R2R3A_RECOVERY_PROPOSAL_20261210.json)
  (retains arm 0, nine new launches if separately authorized).
- [R2/R3a recovery execution result](C30E_E1_R2R3A_RECOVERY_RESULTS_20261210.json):
  recovery was executed with arm 0 imported and stopped at the first new
  mandatory failure (arm 1, cpu cold_on_1: accounting reconciliation —
  mandatory pre_moe coverage missing / verify regions present); the
  remaining eight arms were not executed and the campaign was not
  finalized. E1 remains unqualified pending independent review.
- [R2/R3a diagnostic phase-attribution fix](C30E_E1_R2R3A_PHASE_FIX_20261210.json):
  source review traced the arm-1 accounting failure to the compile-gated
  diagnostic driver not establishing `g_q36_prefill_timing` around the cold
  prefill forward (misattributing S=64 MoE work to verify regions). The
  driver now mirrors the production timing context; a control exercising
  the actual `moe_gq_run` classification passes for cold/continuation/
  warm contexts. Only isolated diagnostic binaries were rebuilt (ordinary
  preprocessed source identical); both CPU arms' matching capture hashes
  are preserved as numerical evidence without reinterpreting the failed
  arm. Future execution requires separate authorization.
- [R2/R3a readiness v3](C30E_E1_R2R3A_READINESS_V3_20261210.json): refreshed
  ten-spec readiness bound to the corrected v3 diagnostic binaries
  (readiness SHA-256 `eb225188…`), computational settings proved identical
  to v2 apart from binary/paths. Retained evidence applicability is
  documented there; R3a ON-arm accounting, warm restoration, Metal arms
  and all comparisons still require new execution. Zero arms executed
  under v3; E1 remains unqualified.
- [R2/R3a V3 harness fixes and control](C30E_E1_R2R3A_V3_HARNESS_FIXES_20261210.json):
  V3 readiness anchor and the authoritative CPU MoE call-count relation
  (`pre_moe_calls == 2*pre_moe_hold_calls`, Metal bypass only with positive
  execution evidence); 13/13 focused model-free checks passed.
- [R2/R3a V3 execution result](C30E_E1_R2R3A_V3_RESULTS_20261210.json):
  ten-arm V3 campaign stopped at the first mandatory failure (arm 6,
  metal cold_on_1: `mode_region_call_relations` — inner pre_moe count
  3496 vs 2*hold 6798). Six valid arms and 16 all-equal CPU comparisons
  retained; three Metal arms unexecuted; not finalized. E1 remains
  unqualified pending independent review.
- [R2/R3a mixed-hook analysis and recovery proposal](C30E_E1_R2R3A_MIXED_HOOK_ANALYSIS_20261210.json):
  the arm-6 discrepancy was derived independently from retained D3/V2/IQ2
  telemetry (2137 gathered + 1165 single-row = 3302 verified bypassed hooks;
  3496 observed + 3302 = 6798 = 2*3399), a bounded Python-only validator
  correction reconciles mixed execution without weakening CPU or Metal gates,
  and the 17-check focused control passed. All seven retained arms and 16 CPU
  comparisons revalidate; a provenance-bound revalidation verdict exists for
  arm 6. A recovery proposal retaining all of them and requiring only three
  new Metal launches is prepared but NOT executed.
  Reporting correction: the mixed-qual-v2 result SHA-256 is
  `36969bccb39f5ac3da9ac2b878c86349907acddd22a581dc9c5e13d8970dfe48`;
  `d1b1e5143f31c99f6439128af3b5485ad3386474ee2a6ef42a14db3dd6804a73`
  identifies the earlier V3 harness control, not the mixed-hook control.

- [V3 recovery behavioral qualification attempt](C30E_E1_R2R3A_V3_RECOVERY_CONTROL_05672D1B.json):
  retained integrity checks passed (89 distinct files and the snapshot digest).
  The one authorized control invocation exited 2 before discovery: the suite
  sets fail-fast internally and rejected the redundant `-f` argument.
  No behavioral assertions ran, no Metal comparisons were settled, and no
  recovery ledger was created. Seven-arm import and ordinal 7 admission remain
  unqualified. No retry or model launch; E1 remains unqualified.

- [Separately authorized V3 recovery control](C30E_E1_R2R3A_V3_RECOVERY_CONTROL_75A23BE1.json):
  all four model-free tests passed. All seven retained arms passed execution and
  accounting validation. A disposable ledger accepted the imported Metal
  cold-on-1 source, settled the three due Metal comparisons (19/19 due), and
  admitted ordinal 7 through the dependency and order checks. The 89 retained
  file hashes matched before and after. No actual recovery ledger or target
  launch; E1 remains unqualified.

### Current eight-row acceptance matrix

“Accepted (scoped)” closes only the stated criterion for the identified
candidate/profile. `Pending disposition` is not a waiver or a new execution
authorization. Evidence IDs resolve in the offline review.

| # | Obligation and criterion | Exact evidence / candidate applicability | Current disposition | Remaining gap |
|---:|---|---|---|---|
| 1 | Named arithmetic satisfies its existing integer `max_norm≤1e-5`, f32 `≤0.01`, batch-one identity and sole approved 256×1 exception; no fitted model tolerance | O1 retained layer-0 oracle recomputed identically; CPU quant source/tables and Metal GEMV/GEMM bodies bind to final D3 candidate C2; F1/F2 same-link controls bind all recorded C inputs | **Accepted, named operations/inputs only** | Un-oracled attention/projections/non-IQ2/activation claims and full-graph mathematics are not supplied by this local oracle. R1a executed 2026-12-10 supplies only the named exact DeltaNet cases (headed/scalar recurrence, causal-conv ring order, decay 0/1/1/2, saturated exact gates) and block-vs-serial schedule equivalence; general transcendental/projection accuracy remains unclaimed and no full-model reference was introduced |
| 2 | Whole-capture repeatability: two distinct files per backend/shape, exact equality | V5: 12 valid arms, six pairs on C1; P2: eight valid entries, four pairs on C2 (CPU binary identical to C1; Metal diagnostic binary differs). A1 revalidates all 20 files and ten pairs | **Accepted for these pinned cells; campaigns closed** | V3 R2 separately demonstrates repeatability for the tested restored-cache continuation; upper-context and speculative paths remain outside this evidence. Do not rerun V5/P2 |
| 3 | Complete logical K/V, DeltaNet rec/conv, ordered checkpoint routes/IDs and requested full logit rows; no capacity/sparse substitute | V5/P2 full capture validation, X1 exporter controls, A1 frozen-position checks; within-backend K/V persistence over 8 positions (V5) and 64 (P2); R1a candidate-code KV addressing, 1024→1536 growth preservation with shorter-request stride retention, and prompt-cache exact restore plus fail-closed corruption rejection with caller cold reset | **Accepted structural completeness, exact persistence and repeatability; R1a named storage/cache-I/O functions exact on synthetic Models** | Not an oracle of all intermediate transitions, every prefill logit row, or every continuation route. R1a synthetic cache I/O is not R2 full-model restored continuation |
| 4 | Correct cold continuation; separately matched restoration/transactions | P2 cold end192 and shared-prefix checks; R2 V3 matched cold-store, restore and teacher-forced continuation within each backend | **Bounded cold continuation accepted; R2 restored continuation passed** | Scope is a 64-token restore and ends 65/66. Post-restore prefix routes are absent by design. Speculative transactions and production miss-branch execution ordering are not independently demonstrated by these warm hits |
| 5 | Real CPU path; Metal registration→submission→Completed→publication→consumer, per-phase conservation, positive gathered D3 and no prohibited fallback | C2 accepted `8ae111e2`/v6 binding; P2 manifests/execution JSON; V5 execution on C1; F1/F2 final-source same-link controls | **Accepted D1–D4 ordinary pinned path, including gathered D3** | Does not qualify optional layer-wide fusion, GPU down/KV, qpack dispatch, alternate families or real driver faults |
| 6 | Mapping/owner retention, typed fallback terminal conservation, retirement, owned cleanup; no early release or surviving child | F1/F2 exact candidate source; F3–F5 exact backend/result ABI, reconstructed earlier caller sources; accepted process-owned mapping contract; P2 verified normal/observer cleanup | **Accepted exercised scopes; historical failures preserved** | R1b executed 2026-12-10: the combined terminal fixture rebuilt against the current candidate caller/backend reproduced the exact dense 1/0, second-GEMV 2/1, later-chunk 130/128 and standalone-GEMM 0/0 CPU/discarded counts with once-only releases and coherent metadata, superseding the source-delta caveat for these slices. Shared/off-profile rows still require explicit dispositions; actual driver Error remains untested/fail closed |
| 7 | Accurate phase/envelope accounting, fail-closed resource/campaign controls, privacy and provenance | S1 corrected native-pressure contract and cleanup; P2 eight-entry ledger and import provenance; D1 historical r2 42+15 checks; A1 read-only 35 source checks and 15 retained runtime assertions; R3b executed 2026-12-10 ([binding](C30E_E1_R3B_20261210.json)): production timings egress allowlist (exact fields/regions×metrics, finite numerics, str-type-checked fixed reuse enums), qualification workload requires the fd secret channel (argv keys rejected), persists no payload/model/URL/path or unsalted text hashes and prints no HTTP bodies (in-memory comparison; safe-fields compare), malformed-input/writer fixed diagnostics, private command-line process classification serialized as pid/ppid/etime/fixed class (direct + interpreter/wrapper controls) — v3 valid after the review corrections, v2 valid, v1 failed harness run preserved | **Supervision/cleanup accepted; C30d source applicability established; R3a V3 runtime accounting passed in the pinned diagnostic profile; production privacy qualified for the tested egress boundaries** | No `Q36_EXEC_PROFILE=1` runtime data in V5/P2; R3a separately demonstrates OFF/ON noninterference, CPU and mixed-Metal cold prefill accounting, route-less warm restore without prefill, and decode whole/hold/down coverage for the two frozen steps (OMP=1). No claim of new 57/57 qualification or multi-worker/verify coverage. Historical private evidence unchanged; convenience launchers unchanged; owner credential rotation remains separate |
| 8 | Preserve independent numerical observations; distinguish diagnostics from a signed equivalence claim | Retained reference CPU repeats and full-row comparisons; O1 selected native arithmetic; V5/P2 evaluated per backend | **Reference evidence accepted; equivalence remains research** | No full-graph bound or automatic same-token/state rule adopted. Unexplained concrete native defects still disqualify; a new full-model reference is not proposed |

### Remaining scope decisions and stopping boundary

- **Completed:** V5, independent P2 selection, S=64 gathered prefill, cold
  end192, repeatability, shared-prefix KV checks, corrected pressure-aware
  supervision and successful owned/observer cleanup. No further launches for
  these already answered questions.
- **Historical lifecycle investigation complete:** initialization/shutdown
  serialization, admission closure/drain, registration retirement/mapping
  ownership, admitted device queries, slot lifecycle, older GEMM ownership,
  async terminal ownership/cleanup, spinner stop/join/shutdown — all resolved
  to their verified classifications with retained evidence bindings. No
  additional execution required for ordinary E1 profile.
- **Outstanding limitations (not missing execution):**
  - General native mathematical claims beyond R1a's named exact cases
  - Final review of the scoped R2/R3a results
  - Upper-context scope (R4 deferred to E4 by decision, no maximum-context claim)
  - Shared/off-profile safety and speculative-scope dispositions (speculation remains disabled)
  - Production privacy egress qualified for R3b tested boundaries only
  - Production caller cold-reset ordering addressed by source review and diagnostic driver's mirrored miss branch; successful restore campaign does not independently prove production caller's complete miss-branch execution ordering
  - No `Q36_EXEC_PROFILE=1` runtime data in V5/P2; no 57/57 qualification; no multi-worker/verify-mode claim
  - Optional layer-wide fusion, GPU down/KV, qpack dispatch, alternate families not qualified
  - Real Metal driver `Error` untested; fail closed on observation
  - Current source/build binding does not qualify a future changed cache/privacy/accounting diagnostic build
- **Historical, not repaired retroactively:** v4 interpreter/monitor failure;
  original P2 swap-growth abort and subsequent reuse refusal; Option B
  sustained-WARN abort. The last is a resource-policy failure, not a
  demonstrated inference defect. Original ledgers, locks and verdicts stay
  unchanged; a later successful campaign does not convert them into passes.

**Stopping boundary:** All executable workstreams (V5, P2, R1a, R1b, R2/R3a V3 recovery, R3b) are complete and accepted within their tested scopes. Ten valid arms and 32 equal comparisons are accepted. Historical lifecycle investigation complete — all eight lifecycle properties resolved. No further launch, service, implementation, rebuild, supervisor change, cache implementation, threshold change, E2 or C31 is authorized. R4 remains deferred.

**Final E1 verdict: QUALIFIED WITHIN THE APPROVED ORDINARY PINNED CPU/METAL OBSERVATION PROFILE.**

No mandatory ordinary-profile engineering obligation remains unresolved. Row 27 (actual Metal driver `Error`) is an explicit qualification limitation — **UNTESTED — FAIL CLOSED ON OBSERVATION** — not a mandatory closure experiment. Two shared safety obligations (rows 3, 4) require independent scope-decision approval — they are retained obligations with evidence bindings, not automatic PASSes. Row 6 (slots) is classified as off-profile with shared safety satisfied; refill concurrency untested; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch. All remaining items are scope limitations and exclusions, not missing execution.

**No self-authorization of E1 or E2. E2 is eligible for separately authorized implementation.**

---

## Historical records — superseded proposals and preserved dispositions

Everything below records the decision state at its original checkpoint.
Old “current”, “pending”, “not launched” and “authorize P2” statements are
historical quotations in substance, **not** current statuses or permissions.
The current ledger above closes the P2 campaign without deleting any failure.

**Latest clean-host disposition (2026-12-10):** two newly qualified CPU
prefill observations were independently revalidated and imported; all six
authorized fresh arms passed under the unchanged corrected relaxed contract.
Both Metal prefill and both backend end192 repeat pairs are byte-exact;
all four within-backend shared 64-position KV comparisons pass. Both older
aborted campaigns remain unchanged. See
[clean-host recovery evidence and binding](C30E_E1_CLEANHOST_20261210.md).
Execution is complete and stopped for independent review.

**Final verdict (incorporating completed historical lifecycle investigation and independent architectural review): E1 — QUALIFIED WITHIN THE APPROVED ORDINARY PINNED CPU/METAL OBSERVATION PROFILE.**

**Previous bounded recovery disposition (2026-12-09):** cross-campaign reuse
was refused on retained evidence; fresh Option B stopped after two valid CPU
prefill arms and a failed Metal prefill r1 at the unchanged sustained-WARN
gate. Five further arms were not launched; end192/shared-KV checks remain
blocked. Original ledger/lock unchanged. See
[recovery results and binding](C30E_E1_RECOVERY_20261209.md).
No further target execution; **E1 remains unqualified**.

**Status: policy accepted in principle; the v4 campaign stopped after its first
attempt, and the fresh v5 initial campaign is now complete.** E1 is
**qualified within the approved ordinary pinned CPU/Metal observation profile**.
The v5 authorization is spent; no further Colibri target
launch, inference-service start, capability enhancement, E2 or C31 is
authorized here. The [master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) governs
safety and authority; the CCTV placement and preinstallation observer contract
remain frozen. The v5 campaign reused the same 12 workload cells as the
[v4 matrix](C30E_E1_TARGET_EXECUTION_PREPARATION.md#4-bounded-initial-ordinary-campaign-12-authorized-stopped-after-first-attempt)
with fresh specs, evidence paths and ledger, plus the retained diagnostic
binaries and corrected supervised runner. It does not waive any correctness
or safety obligation. See §5 for the current result and remaining procedure.

**Historical status descriptions remain historical and must not be rewritten as if their original verdicts had passed.**

**Separate 2026-12-09 decision (new, narrow authority).** Independent review
accepted the scoped gathered-D3 diagnostic in `8ae111e2` and its v6 model-free
qualification. The **separated eight-arm workload matrix** (four S=64
parallel-prefill arms and four cache-disabled cold end-192 continuation arms,
CPU/Metal ×2) and the **deterministic synthetic P2 selection procedure** are
architecturally approved. P2 binding is complete without regenerating it: the
original accepted snapshot digest remains the selection input. This decision
authorizes the isolated candidate build and static campaign preparation only;
it does **not** launch an arm, qualify E1, reopen cache reuse, change any
threshold, or authorize E2/C31. A further independent review of the actual
target binaries is required before any launch; the four prefill arms must be
settled valid before any end-192 arm. Evidence root:
`c30e-e1-evidence/target-candidate-20261209-d3-v1` and
`c30e-e1-evidence/target-matrix-20261209-synthetic-p2-v1/arms`.

**Campaign stop record (2026-12-09).** Under the selected relaxed Darwin
profile, three prefill arms qualified (`cpu-prefill64-r1/r2`,
`metal-prefill64-r1`); both CPU captures are byte-identical and the Metal arm
produced 2,137 in-prefill path-specific D3 records with reconciled accounting.
`metal-prefill64-r2` was aborted fail-closed by the unchanged 300 MiB swap-growth
gate (2843.9375 → 3267.75 MiB) with verified SIGTERM cleanup and no observer or
process-group leak; the campaign ledger retains one unresolved arm and its lock,
and no end-192 arm was launched. The parser additionally hit an unbound
`d3_bounds` while the terminated arm lacked a teardown marker; that defect is
preserved with the evidence for review. Thresholds were not relaxed and the
campaign was not resumed, per the stop rule. Record:
`arms/campaign-results-20261209.json`.

**Supervisor corrections and bounded recovery (recorded, not a launch).**
Independent review required: safe `d3_bounds` handling on incomplete markers;
campaign-level freezing of the selected resource policy; an execution swap
ceiling derived from the measured pre-launch baseline; mandatory stop on
unknown/unavailable native pressure; evaluation of recorded pressure
transitions (a CRITICAL event is never lost by a later NORMAL sample); event-
based sustained-WARN timing; and verified observer cancellation/callback
lifetime before cleanup. The shared evaluator is now
`c30e_e1_resource_policy.evaluate_execution`; 44 focused controls and a fresh
model-free profile fixture pass. The fourth arm is separately reconciled as a
**failed** swap-growth abort (2,843.9375 → 3,267.75 MiB, SIGTERM exit −15, no
children or observer leak). Directly observed WARN sysctl level 2, minimum free
21%, +160 pageouts, compression growth and swap growth are recorded; no memory
leak is diagnosed. The unresolved ledger and lock are preserved unchanged.
Recovery proposal: with explicit cross-campaign reuse approval and an identical
frozen policy identity, import the three valid prefill observations and rerun
only `metal-prefill64-r2` before the four end-192 arms (5 launches); otherwise
rerun all four prefill arms then the four end-192 arms (8 launches). No launch
is authorized here. Records:
`arms/reconciliation-20261209.json`, `arms/recovery-proposal-20261209.json`.

**Architectural position.** Colibri is an independent inference engine;
llama.cpp is an independent comparative implementation, not an absolute
mathematical authority. Cross-engine numerical disagreement does not by itself
prove a Colibri defect, byte identity is not imposed as an automatic native
requirement, and a different top token is not automatic proof of a defect.
Equally, an unexplained discrepancy is not dismissed merely because the
implementations differ. Proven arithmetic defects, invalid state transitions,
unexplained within-backend instability and unsafe execution remain
disqualifying. No numerical tolerance is invented or inferred from observed
gaps, historical disagreement or this small workload. **Native target evidence
collection does not depend on a full-graph cross-engine bound, rank equivalence
or aligned independent state export.** Native state correctness still requires
mathematical, structural and continuation evidence, not repeatability alone.

**Verdict vocabulary.** `accepted` = previously accepted evidence closes the
exact scoped row; `pending` = instrumentation and authority exist but required
target evidence has not been collected; `uncovered` = no reviewed procedure or
capture exists; `failed` = observed disqualifying result; `not applicable` =
only with a reviewer-recorded reason; `not a pass` = no promotion from a
diagnostic or different-context result.

## 1. Historical eight-row proposed acceptance matrix

| # | Obligation | Required acceptance criterion | Previously accepted evidence | Remaining evidence required | Disposition | Justification for change |
|---:|---|---|---|---|---|---|
| 1 | Mathematical correctness of relevant computation paths | Each named operation correct on recorded packed inputs via integer/high-precision oracle; integer `max_norm ≤ 1e-5`, f32 `≤ 0.01`, batch-one byte identity and sole 256×1 exception unchanged; each backend judged separately; no new kernel tolerance | Actual layer-0 IQ2 double oracle (nine rows, 4,608 lanes per matrix) and weighted-sum checks; `invalid=0` operation reports; compile-gated build provenance | Verifier binds oracle and final candidate source/objects/effective config; a separate oracle for any newly claimed SwiGLU/IQ3-down/reduction attribution | **accepted (scoped)** for tested operations; **pending** for final binding and new claims | None. Operation limits are unchanged; the oracle validates arithmetic only and cannot supply full-model logits, routing, state or token decisions |
| 2 | Reproducibility within each pinned backend | Two same-build/config/shape executions per arm and checkpoint with zero mismatches in the whole capture and committed tokens; whole-file SHA-256 equality of two distinct captures | Reference llama.cpp CPU: two replays byte-exact on all logits, IDs and weights (`D_ref = 0`); capture validator fixture PASS (18 records / 580 bytes); runner `--compare` controls | Valid supervised CPU and Metal × ends 8, 9, 37 × two repeat captures under a newly reviewed campaign; no within-backend target comparison exists yet | **accepted** for the reference; **pending** for Colibri target arms | None. Reference repeatability is not transferable to a different engine; a mismatch stays a failure of the advertised byte-reproducibility claim, never a tolerance |
| 3 | Integrity of KV, DeltaNet and other live model state | Complete logical live K/V (f16) rows and every DeltaNet rec/conv cell; exact shape/record count; within-arm identity **plus** native mathematical, structural and continuation validation; no allocated capacity, hash or sparse slice substituted | Model-free writer/validator fixture PASS and 18-field shape; retained sampled state is not full state | Valid monitored target captures, native state/continuation checks; independent aligned state export only for a separate cross-engine claim | **pending / uncovered**; stopped first attempt is not a valid arm | Cross-engine state equivalence is unresolved research, not native admission; repeatability alone is insufficient |
| 4 | Valid state continuation and reuse | Cold/reuse pair under a separately approved reuse procedure; exact committed order, positions and state generations; no rejected state reachable or duplicate publication | Within-backend position-34 rejection settled in each backend; normal Metal lookup/MTP refusal under the safety gate | Approved reuse procedure and matched logical reuse pairs; full-depth transaction controls; controlled Metal verify only under its own authorization | **uncovered / deferred** | None. A normal refusal does not qualify verification; explicit scope disposition is required if the obligation is revised |
| 5 | Actual CPU and Metal execution (dispatch, completion, publication, consumption) | CPU-only build availability and f16 KV; Metal: mapped registration → eligible command → commit → actual `Completed` → publication → first consumer, with per-phase submitted = completed = published = consumed; no pending/discarded/injected/failed dispatch; no flag-only arm or silent CPU fallback counted as Metal | Gated build provenance (Metal links qpack with dispatch prohibited; CPU links no qpack); runner process/phase evidence binding; 13/13 focused controls including live device-error stop; retained positive dispatch diagnostics | Clean supervised v4 launches with per-phase Metal accounting and CPU path confirmation | **pending**; first CPU attempt failed before execution evidence | None. Requested flag, linked symbol, check-only invocation or orphaned output is not dispatch evidence |
| 6 | Safe fallback, resource ownership, retirement and cleanup | Pre-submit refusal may recompute; after submission reconcile terminal state, publication and output or fail closed; owner lease drain; mapped lifetime; shutdown/refusal interleavings; terminate only the owned process group with no survivors; real device error is `untested / fail closed`, not `pass` | Simulated post-submit terminal, pre-submit fallback, dense refusal, owner fixtures, V2 controls, synthetic device-error stop; accepted process-owned CLI/serve lifetime | Final-candidate applicability and **demonstrated monitored target cleanup**; incident recovery and any fresh campaign require separate review | **accepted (scoped synthetic)**; **failed/incomplete** first target cleanup verification; **untested** real driver error | None; process later absent is not a verified monitor cleanup |
| 7 | Accurate accounting and preservation of existing safety invariants | Legacy and v2 process-cumulative accounting reconcile per phase; 19-region phase/envelope/no-double-count ledger; admission and stop gates; campaign lock and fail-closed ledger; C30d/privacy/provenance | Lock-before-read, campaign identity binding, durable atomic verdicts, interruption refusal and later-arm refusal; 15/15 and 8/8 model-free controls; non-launching v4 validation | Resolve interpreter/monitor failure; then actual per-phase target accounting, emitted-value privacy, C30d r2 (42 offline + 15 runtime; 57 total) and 19-region binding, restoration | **accepted (model-free scope)**; **failed first target-monitor attempt**; target actuals pending | None. Process-cumulative evidence is not a per-kernel or per-checkpoint dispatch trace |
| 8 | Independent cross-engine numerical observations | Retain full independent rows/routes and disagreements as research; compare offline without automatic byte/rank/token equivalence or fitted tolerance | Two accepted, exact llama.cpp CPU replays with 800 routing records; end-8 investigation and end-9 full-row metrics | Aligned export and signed bound **only if later claiming equivalence**; offline diagnostic comparison after valid native captures | **reference evidence accepted; equivalence unresolved** | Cross-engine equivalence is not a prerequisite for native evidence collection or automatic native pass/fail; a concrete native defect remains disqualifying |

## 2. Historical obligation-by-obligation ledger

### A. Correctness, reference and decisions

| Obligation | Criterion | Accepted evidence | Remaining | Disposition | Change justification |
|---|---|---|---|---|---|
| Selected-operation oracle | Real packed codes/scales, independent double/integer checks, unchanged thresholds | Retained actual-layer oracle and reports | Bind to final candidate; new oracle for any newly claimed operation | accepted (scoped) | none |
| Cross-engine full-model bound | Only required for a future explicit equivalence claim; `D_ref = 0` alone does not establish bias or `Q` | Repeatability exactly measured; full-graph budget unsigned | Independent propagation/bound review if equivalence pursued | unresolved research, not native launch blocker | architectural separation |
| Native discrete decisions / rank | Native IDs/order, committed positions and transactions valid; compare reference ranks diagnostically | Reference rows and historical top-choice data | Valid native capture and continuation; signed margin rule only for optional equivalence | pending native / unresolved research | no strict cross-engine same-ID gate |
| Independent live-state bound | Cell-wise `D_ref_state`, `Q_state`, `B_state` only if claiming cross-engine state equivalence | no aligned reference export | Aligned export and signed bound for research; native state verified independently | unresolved research, not native launch blocker | no automatic native pass from missing cross-engine data |
| Reference repeatability | Two pinned reference runs, full-row equality | Two clean monitored replays, byte-exact logits/IDs/weights | none for this row | accepted | configuration clarified as requested 64 / effective 256; documented upstream padding, no input/position change |
| Freeze prefix, checkpoints, capture shape | Hash-bound IDs, ends 8/9/37, 18-field shape | Frozen prefix SHA-256 `6441dd…99964d`; v4 shape/spec validation | Verifier signature on the frozen manifest | accepted (scoped) | none |
| Candidate and artifact binding | Exact build/source/transitive inputs, binaries, specs, snapshot and execution environment | 112 read-only checks passed in `offline-candidate-binding.json` | Incident review and fresh campaign authorization; binding is not runtime evidence | accepted offline / blocked campaign | no numerical prerequisite |

### B. Execution, safety and accounting

| Obligation | Criterion | Accepted evidence | Remaining | Disposition | Change justification |
|---|---|---|---|---|---|
| Actual CPU execution | CPU-only availability, f16 KV, no prohibited path | Gated CPU build; exact env/phase exclusions; runner checks | Authorized v4 CPU launches | pending | none |
| Actual Metal execution (D1–D4) | Positive registration→command→completion→publication→consumer; typed refusals classified | Gated Metal build; synthetic/legacy positive dispatch; v2 accounting controls | Authorized v4 Metal launches with effective evidence | pending | none |
| Pre/post-submit fallback and terminal outcome | Safe recompute only pre-submit; after submit reconcile or fail closed | Pre-submit, post-submit simulated, dense-refusal and v8/v17 controls | Final-candidate applicability; no real driver fault facility | accepted (scoped synthetic) | none |
| Real device/queue error | Fail closed; never claim PASS from injection | Synthetic device-error control stopped its owned child | Explicit `untested / fail closed` disposition | not applicable as a pass; untested | none |
| Owner lifetime, mapping, retirement, shutdown | Process-owned lifetime, lease drain, no early release, applicable shutdown interleavings | Four-owner fixtures, V2 metadata generation, approved CLI/serve matrix, lifecycle fixtures | Final-candidate binding; actual target teardown | accepted (scoped) / pending | none; no concurrent model destruction requirement introduced |
| Async/fault/abandonment applicability | Reuse applicable backend terminals; no non-target API claimed as target execution | Shared-backend fixtures; target uses synchronous IQ2 | Applicability ledger for reachable rows | accepted (scoped) | none |
| Shared admission, counters, metadata | Reachable rows bound, no generic waiver | Reviewed counter synchronization and snapshot controls | Final-candidate applicability | pending | none; excluding a dispatch does not waive shared init/admission/drain |
| Approved GPU KV refusal | Refuse without host mutation or command; CPU KV authoritative | Open/closed KV write/clear refusal controls | Preserve logical KV/state obligations | accepted (scoped) | none; no E1 GPU KV performance gate |
| Resource and campaign gates | Free/swap admission and stop thresholds; one model; fail-closed ledger | Fixture and target gates; non-launching v4 validation; device-error stop | Fix and re-review interpreter/monitor incompatibility before any separately authorized launch | **failed first arm**; ledger and lock retained | none; prelaunch admission did not imply monitored runtime |
| Cleanup and restoration | Owned-group termination only, no survivors; supervised restore with before/after hashes | Reference replays/controls with zero survivors; later incident ps/host check | Verified target monitor cleanup and supervised restoration; incident remains incomplete | accepted (controls) / **unverified first target attempt** | none; later process absence cannot backfill a missing monitor |
| C30d / privacy / provenance | 19-region ledger, actual emitted-value privacy, source/effective launch identity | r2 42 offline + 15 runtime assertions (57 total gate checks); test-local privacy schema control | Independent binding on actual candidate | pending / uncovered | none; a test-local schema control is not production filtering |

### C. Coverage and scope

| Obligation | Criterion | Accepted evidence | Remaining | Disposition | Change justification |
|---|---|---|---|---|---|
| 12 v4 target launches | Ends 8/9/37 × CPU/Metal × two repeats under shared ledger | Specs and non-launching validation pass | Incident review and separately authorized fresh procedure; original lock/ledger cannot advance | **1 attempted, 0 valid, 11 not launched** | none |
| Parallel prefill `S ≥ 64` | Reviewed prefix and capture shape; gathered D3 positive evidence bound | none in the v4 matrix | Separate prefix/cell/capture | uncovered | none |
| Second independently selected prefix | One deterministic P2 of 193 IDs; exact array/digest frozen by independent verifier, with no model-output selection | none | Freeze and review | uncovered | No clear-margin or near-margin claim is made without supporting evidence |
| Matched logical reuse | Cold/reuse pair under approved procedure | none (`COLI_PROMPT_CACHE=0`, `PPL=1` reset state) | Approve separate supervisor/profile adaptation and run pair | uncovered | Cache reuse is intentionally decoupled from end-192 cold continuation |
| Upper-context checkpoint | Pre-declared prefix/context and capture shape | none | Freeze cell or mark uncovered | uncovered | none |
| Controlled Metal verify / speculation | Separate non-bypassing safety-reviewed procedure; normal refusal intact | Normal lookup/MTP refusal; within-backend position-34 settlement | Separate authorization or explicit scope disposition | deferred | none; normal refusal is not verification |
| Dynamic backend alternation | Not required for CCTV placement | none | Explicit deferral record | not applicable (deferred) | none; do not reopen |
| Optional deferrals (layer-wide fusion, D5 GPU down, qpack/affine, other tiers, GLM, generic paths) | Per-operation exclusion with shared safety retained, or row kept and controlled | Linked-but-not-entered qpack; retained gathered D3 | Reviewer exclusion ledger | deferred / pending | none; an exclusion waives no shared safety row |
| E2 / C31 boundary | Only a qualified + architecturally approved E1 permits requesting E2 | Frozen CCTV placement accepted | Independent E1 sign-off | not applicable now | none |

## 3. First v4 campaign incident (historical)

The authorized campaign attempted **only** `cpu-prefill08-r1`. Read-only
candidate/spec/storage/admission binding passed 112 checks (81% free, 0 MiB
swap; 62.41 GiB free storage). The one-off launcher invoked `python3` with
`PATH=/usr/bin:/bin:/usr/sbin:/sbin`; this selected Apple Python 3.9.6, whose
`os` lacks `waitid`. `c30e_e1_memory.py` raised `AttributeError` after spawning
PID 8785 but before periodic monitoring, verified teardown or runner verdict.
The runner failed closed with an `active.lock` and unresolved `started` ledger
row. The one-off procedure aborted immediately; **11 further specs were not
launched**. This is an execution/safety failure, not a numerical disagreement.

The child later exited (log contains `teardown` and 30-token NLL); offline
capture validation found 1,024 complete records / 67,065,920 bytes. A later
process/group query found no survivor, 77% free and 0 MiB swap; this **cannot
recover the missing continuous measurements or runner-verified cleanup**.
No second capture, repeat comparison, Metal execution evidence, per-phase
terminal accounting or valid arm verdict exists. Preserve the 0600 capture
as **unqualified partial evidence**, the failed lock and ledger unchanged.
Private evidence: `target-matrix-20261208-v4/offline-candidate-binding.json`
(SHA-256 `ab73c4b846387189046614b0a6930468b9ffb7d73ab5ae2adfac2b0d6f34510f`),
`incident-review.json` (SHA-256
`d0716dd2bdbd87298f2ea1b35df0134a5704e4729a1bc310e659ca2f5ed7f337`),
`campaign-findings.json`, `campaign/`, `arms/cpu-prefill08-r1/`, and `captures/`.
The private capture directory was restricted to owner access before launch.
No inference service, binary, model, observer or configuration was replaced.

**Smallest further procedure, subject to new independent authorization:**

1. Independently reconcile the spent lock/ledger and the missing process
   monitor; choose and pin a compatible **existing** interpreter (`os.waitid`
   present), validate it without launching a model, and approve a safe fresh
   campaign/paths. Do not clear the historical lock, reuse the capture or
   silently spend a thirteenth launch. No engine rebuild or new reference run.
2. Rebind the accepted binaries/specs, selected-operation oracle, all reachable
   shared safety and exact exclusions. Only after **separate authorization**,
   run the minimum finite native matrix under the existing storage/admission/
   runtime/stop/cleanup gates, one model at a time; abort on the first mandatory
   safety, capture, execution or within-backend repeatability failure.
3. Score complete native captures, routes, logical K/V and DeltaNet state using
   structural **and mathematical/continuation** evidence; repeatability is
   necessary but not sufficient. Compare llama.cpp offline **diagnostically**,
   without any signed-equivalence claim or automatic top-token veto.
4. Then decide the smallest additional native cells for parallel prefill,
   second independent prefix, matched reuse, upper context and C30d accounting/
   provenance/privacy applicability. No such cell is authorized here.
5. Only after each applicable row closes, issue an independent E1 verdict.

## 4. v4 blockers and decisions (historical snapshot)

1. **Immediate stop:** incompatible Python interpreter left an unresolved
   campaign row and unverified monitored cleanup; independent incident review,
   compatible interpreter binding and fresh-campaign authorization required.
2. Complete native state integrity, mathematical/structural/continuation
   checks and actual target execution/cleanup; no valid arm yet.
3. Candidate/profile/exclusion applicability has 112 read-only PASS checks,
   but reachable shared safety and actual effective path still require runtime
   evidence and independent disposition.
4. Coverage dispositions for parallel prefill, second prefix, matched reuse,
   upper context and C30d/privacy obligations.
5. A separately authorized finite campaign and supervised restoration with
   before/after hashes; never resume the failed original ledger.
6. Cross-engine full-graph numerical/state equivalence remains unresolved
   **research**, not a native admission gate or an automatic native defect.
7. Controlled Metal verify and alternation remain deferred; normal speculation
   refusal stays in force.

**Disposition: reference experiment closed; native acceptance policy
distinguished from unresolved cross-engine equivalence. One attempted target
arm is incomplete due to a monitor/interpreter failure; no other launch.
E1 remains unqualified. Stop for independent architectural review.**

## 5. Historical v5 result and then-proposed closure procedure

This current addendum supersedes the campaign-status rows and next-procedure
statements in §§1–4 for the fresh v5 campaign; the v4 incident remains
historical and its evidence is unchanged. Direct user authorization covered 12
sequential target arms: CPU/Metal × ends 8/9/37 × two repeats. All 12 passed
supervised structural-capture and effective-execution gates. Each backend's
three repeat pairs are whole-file SHA-256 exact, including complete logical
K/V and DeltaNet state, ordered routing records, committed IDs and raw logits.
The per-arm evidence and cross-engine diagnostic-only comparisons are retained
in the private
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v5/campaign-reconciliation.json`
(SHA-256 `505e85fc2bf1003629b7c071ea14d546f912619767fdf3dab908b7f2ee574c4d`).
The seven originally recorded v4 incident-artifact hashes still match.

For these bounded cells, CPU-only execution/f16 KV and actual Metal mapped
registration, dispatch, completion, publication and consumption are
demonstrated. Per-phase Metal accounting reconciles; no eligible CPU fallback,
unknown, pending, discarded, injected or errored work was reported. Resource
and cleanup gates passed: minimum free memory 23%, maximum absolute swap
263.8125 MiB, no timeout or monitor stop, and no owned survivors. The CPU and
Metal top-1 IDs match at ends 8/9/37 (16/471/198); their full-logit, route and
state differences remain diagnostic research, not automatic native failures
or a cross-engine equivalence claim.

**E1 is not qualified.** Exact repeats and complete capture structure do not
prove native state mathematics or continuation correctness, and this campaign
does not cover parallel prefill (`S>=64`), another independently selected
prefix, matched state reuse or upper context. The minimum next procedure is:

1. Independently review and bind the v5 arm evidence to the already accepted
   candidate, then run mathematical, structural and continuation checks over
   captured logical K/V and DeltaNet state using the existing selected-operation
   oracle. Do not repeat the completed arms or reference collection.
2. Separately review and authorize the smallest missing native cells: parallel
   prefill with positive gathered D3 evidence; a second independently selected
   prefix; a cold/matched-reuse continuation pair; and an upper-context
   checkpoint. These remain uncovered until reviewed evidence exists.
3. Bind the existing C30d r2 package (42 offline checks, 15 runtime
   assertions; 57 total gate checks; and the 19-region
   phase/envelope/no-double-count ledger) to the actual candidate; close
   applicable emitted-value privacy, effective-launch and cleanup review.
   Reuse accepted checks unless a concrete identity gap is found.
4. Stop for independent review and issue an E1 decision only after each
   applicable row is closed or explicitly dispositioned. No further launch,
   service startup, E2 or C31 is authorized by v5.

## 6. Historical offline review and conditional closure matrix

This addendum records offline work after commit `9c619ec4`; it does not amend
the accepted architecture or authorize target execution. No model launch,
reference replay, service start, rebuild, inference change, or tooling change
was made. The v4 failure and its evidence remain untouched.

### 6.1 Candidate binding and native correctness findings

The v5 specifications bind the accepted candidate's gated CPU and Metal
binaries (`301fa35e…` and `c35d9ec0…`), source
`c/qwen36.c` SHA-256
`9f1bc003071cae1d2b29b6e018f2897a6bc95f1c4d849e9647cd012bc327f63d`,
the frozen snapshot SHA-256
`8f9589d91d7b4f41f912d758436205b537055227a8c4ff38b8a2ee8c06774d18`, and
prefix SHA-256
`6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d`.
The private reconciliation remains
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v5/campaign-reconciliation.json`
(SHA-256 `505e85fc2bf1003629b7c071ea14d546f912619767fdf3dab908b7f2ee574c4d`).
The existing offline validator rechecked all 12 files against the specs and
arm ledger; all six whole-file repeat pairs matched. For each backend, K/V
positions 0–7 are byte-identical across the end-8, end-9 and end-37 captures.
This confirms complete structure, repeatability and shared-prefix
consistency—not mathematical correctness of those state values.

The retained selected-operation oracle (`prefill-review.json` SHA-256
`7d5782fbee25ecbdd4455682e803dcc193bdc2df0320cc1c3294ad5dd66a942b`) is
bound to the same GGUF SHA-256
`627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203` and
prefix, but to an earlier trace/build at Git head
`0cb0eab19b7101442c94d623e23f96340a91cb5f`. It checks selected layer-0
IQ2 gate/up rows and weighted sums against the independent operation oracle;
it is reusable only for that named packed-input arithmetic scope. It does
not bind every v5 operation input, all layers, full logits, routes, or complete
K/V and DeltaNet mathematics. No full-state mathematical correctness or
continuation claim is accepted from exact repeats, finite values or structural
completeness alone. Cross-engine differences remain diagnostic observations,
not automatic native failures.

### 6.2 C30d r2 applicability and gaps

The r2 `c30d_preflight.py` command reports 57 total checks: 42 source/offline
checks plus 15 runtime assertions over six retained request rows. The
model-free E1 closeout control independently reran those 15 runtime
assertions and actual ON/OFF envelope reconciliation; it does not rerun the
42 offline checks, which include a scratch build. The retained 19-region
ledger is accepted for the historical C30d side-engine run. Its source hash
was `d16224b3d8f7c0c846c7993f67450ed400a3314c4ddb653adf514d330b462370`,
its r2 side binary hash was `f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`,
and its baseline executable was `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`.
Those are not the v5 candidate source and gated CPU/Metal binaries; the r2
records therefore do not establish C30d accounting on the v5 target
executables. The r2 side-engine shutdown and original-service restoration
are recorded as successful (`stopped=yes`, port free, `RESTORE_OK`), so no
historical cleanup failure is inferred.

**Production privacy is failed/unqualified for the retained evidence
package.** The bounded privacy control exercises only synthetic records and
explicitly reports production privacy as unqualified. The retained C30d
request artifacts contain raw prompt/completion data, and the process
verification artifact contains a credential-bearing command line. The
original private evidence is preserved unchanged; do not copy credentials or
request content into qualification artifacts. Treat the credential as
exposed and rotate it if it is still valid. No production emitted-value
filter or sanitized process-evidence path is established.

### 6.3 Finite remaining workload preparation

The remaining target work is separated into two launch cells. Cache reuse is
not combined with either launch authorization; it requires a separately
reviewed procedure.

#### Independent second-prefix freeze procedure

The independent verifier, not the campaign runner or a trial target process,
shall select P2 before target execution. P2 means exactly 193 model token IDs:
`P2[0:64]` is the shared first-prefix and `P2[0:193]` is the 192-input
end-192 full sequence. The procedure is:

1. Bind the exact candidate snapshot, exact tokenizer vocabulary and pinned
   Python 3.14.8 manifest. Bind no target binary or observed output to selection.
2. From an approved plain-text corpus manifest, derive a fixed selection seed
   from the candidate snapshot digest and corpus digest. Select a
   deterministic, offset-bounded 193-ID window. Selection shall not use logits,
   rankings, margins, routing, trial runs or model outputs.
3. Verify all 193 IDs against the frozen vocabulary, canonicalize P2 as
   `{"prompt_ids": P2[0:64], "full_ids": P2}`, and freeze the exact array plus
   SHA-256 digest in an independently signed manifest.
4. Reject or reseed only for concrete manifest/tokenizer validity failures.
   Repeating the selection is not an output-margin trial.

No clear-margin or near-margin claim is made here. The retained evidence has
no model-output margin measurement for P2, and such a label would require
separate evidence. P2 is not frozen yet; its exact IDs/digest remain an
independent-review blocker.

#### Parallel prefill: 4 target arms

All four arms use P2 once frozen, the exact candidate snapshot and pinned
Python, `COLI_PROMPT_CACHE=0`, `PPL=1`, f16 KV, `end=64`, `rows=64`,
`logit_rows=1`, and the existing cache-disabled effective profile.

| Arm | Exact input/capture | Mandatory assertions | Launch count |
|---|---|---|---:|
| CPU parallel prefill, repeats 1/2 | `prompt_ids=P2[0:64]`; `full_ids=P2[0:67]`; 40 layers, 10 attention layers, all 40 routed layers | Complete 7,744-record logical state/route capture, 68,517,664 bytes; raw final-row logits; CPU-only routing and no Metal dispatch; repeat pair SHA-256 exact | 2 |
| Metal parallel prefill, repeats 1/2 | Same P2 and shape | Complete same-size capture; positive gathered D3 dispatch with submitted=completed=published=consumed; no fallback, discarded, injected or eligible-but-unconsumed work; repeat pair SHA-256 exact | 2 |

Positive D3 plus complete ordered routes and logical state is the acceptance
unit for this cell. It does not add cache reuse or an upper-context claim.

#### Cold end-192 continuation: 4 target arms

All four arms use P2, `prompt_ids=P2[0:64]`,
`full_ids=P2[0:193]`, `end=192`, `rows=1`, `logit_rows=1`, f16 KV and the
existing cache-disabled supervised profile. This is bounded end-192 coverage,
not maximum-context qualification.

| Arm | Exact input/capture | Mandatory assertions | Launch count |
|---|---|---|---:|
| CPU cold end 192, repeats 1/2 | 192 input positions; fresh process/start, no cache restoration | Complete 7,824-record logical state/route capture, 70,979,492 bytes; raw logits and ordered routes; repeat pair SHA-256 exact | 2 |
| Metal cold end 192, repeats 1/2 | Same P2 and shape | Complete same-size capture; effective Metal execution and per-phase dispatch accounting; repeat pair SHA-256 exact | 2 |

The four prefill captures require approximately 274,070,656 bytes and the
four cold captures approximately 283,917,968 bytes. Retain at least 256 MiB
free storage beyond both sets and logs/manifests.

Fresh admission remains at least 40% free memory and no more than 2,600 MiB
absolute swap. Stop below 20%, above 2,900 MiB absolute swap, on missing
readings, more than 120 seconds, device/queue failure, capture or repeat
mismatch, or uncertain cleanup. The v5 23% minimum-free result is historical
context only and does not relax these gates.

#### State-correctness assertions

Minimum source-bound assertions are:

- **KV structure:** the full logical K and V array has its predeclared shape,
  finite f16 values, no stale or sparse placeholder, and exact
  position/head/dimension addressing. KV writes at positions 0–63 must be
  reproducible and remain address-consistent across continuation.
- **DeltaNet:** every linear-attention layer has complete recurrence and
  convolution cells with exact shapes and finite values; captured transitions
  must satisfy the existing source recurrence/control implementation.
- **Routing/logits:** ordered expert records and IDs match the full row order;
  raw logits are complete; no route or logit is reconstructed offline.
- **Continuation:** P2[0:64] cold prefix and P2[0:193] end-192 transition
  preserve committed position order and state generations. Logical
  continuation does not imply prompt-cache restoration.
- **Minimum oracle scope:** bind the existing layer-0 IQ2 oracle and
  `c30e_e1_numeric_state_fixture.c`/capture fixture to the candidate. They
  prove named packed arithmetic and finite/structural state at fixture scope;
  they do not prove every full-model logit or recurrence transition.
- **Missing evidence:** add only candidate/operation assertions exposed by P2
  S=64 or end-192 that existing fixtures do not cover. No full-model reference
  implementation is proposed.

#### Cache-reuse supervisor adaptation: proposed, not implemented

Keep the existing cold profile unchanged. A separate cache-review profile
would add only cache-hit controls and accounting:

- cold: private empty cache directory, cache save enabled, expected
  `prefill=64`, `restore=0`;
- warm: expected exact 64/64 prefix restore, pair-owned cache directory, no
  prompt prefill on a verified hit;
- evidence: cache lookup/save/restore records, cache/object SHA-256,
  owner/process IDs, KV/DN generations, ordered routes, raw logits and
  committed token sequence;
- accounting: separate cache lookup/save/restore stages; do not count a
  skipped prefill as ordinary prefill or hide it in D3 telemetry;
- cold/warm comparison: exact state, logits and routes within backend and
  exact repeat equality for independent cold and warm captures;
- cleanup: pair-private cache removal or verified ownership-preserving
  retirement, no survivors and no shared cache reuse.

This adaptation remains a proposal; it authorizes no implementation,
cache-hold tooling or target execution.

### 6.4 Historical obligation matrix (superseded by the current ledger above)

| Obligation | Status | Evidence or remaining closure |
|---|---|---|
| v5 ordinary CPU/Metal ends 8/9/37; six within-backend repeats | **accepted (scoped)** | 12 valid arms; complete validated captures and effective execution in the retained ledger |
| Structural logical K/V and DeltaNet capture | **accepted (scoped)** | Complete shapes, record order, finite values and full logical state; shared K/V prefix rows match across checkpoints |
| Selected-operation IQ2 arithmetic | **accepted (scoped)** | Existing independent oracle covers recorded layer-0 packed gate/up inputs and weighted sums only |
| Native mathematical correctness of complete logits/state | **uncovered** | Selected-operation oracle is limited to recorded layer-0 IQ2 frames; no complete state/graph oracle |
| Parallel prefill `S≥64` / positive gathered D3 | **authorized / prepared, not launched** | Four specs bound to D3 candidate binaries; path-specific D3 now mandatory for both Metal groups |
| Parallel prefill S>=64 | **authorized / prepared, not launched** | P2 frozen and bound; four specs statically validated against the new D3 candidate binaries |
| Cold end-192 continuation | **authorized / prepared, not launched** | P2 frozen and bound; four cache-disabled specs statically validated; blocked until all four prefill arms settle valid |
| Matched cold/reuse | **uncovered** | Cache reuse requires a separately reviewed supervisor/profile adaptation |
| C30d 19-region accounting | **accepted (r2 scope); pending candidate applicability** | Actual r2 ledger reconciles; source/binary identity differs from v5 target binaries |
| Production privacy / evidence handling | **failed / unqualified** | Synthetic schema control only; retained request and process artifacts are not privacy-minimized |
| C30d and v5 cleanup/restoration | **accepted (scoped)** | r2 stop/restore evidence and v5 owned-process cleanup both passed; privacy issue remains separate |
| Original v4 first-arm monitor failure | **failed (historical)** | Preserved unchanged; not a v5 arm and not repaired by later process absence |
| Cross-engine differences | **diagnostic only** | Retain observations under the accepted reference policy; no automatic native failure or equivalence claim |

**Final verdict: E1 — QUALIFIED WITHIN THE APPROVED ORDINARY PINNED CPU/METAL OBSERVATION PROFILE.**

No mandatory ordinary-profile engineering obligation remains unresolved. Row 27 (actual Metal driver `Error`) is an explicit qualification limitation — **UNTESTED — FAIL CLOSED ON OBSERVATION** — not a mandatory closure experiment. Two shared safety obligations (rows 3, 4) require independent scope-decision approval — they are retained obligations with evidence bindings, not automatic PASSes. Row 6 (slots) is classified as off-profile with shared safety satisfied; refill concurrency untested; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch. All remaining items are scope limitations and exclusions, not missing execution.

All executable workstreams (V5, P2, R1a, R1b, R2/R3a V3 recovery, R3b) are
complete and accepted within their tested scopes. Ten valid arms and 32 equal
comparisons are accepted. No repetition is authorized.

**Independent architectural review accepted scoped E1 closure.** No
self-authorization of E1 or E2. E2 is eligible for separately authorized implementation.
