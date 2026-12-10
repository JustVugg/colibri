# Smallest remaining E1 closure procedure — proposal only

**Authority now: offline review/documentation only. Nothing below is authorized
to implement, build or execute. E1 remains unqualified.**

**R1 execution status (2026-12-10):** under separate authorization, R1a and
R1b were each executed once, model-free, and both passed under the unchanged
fixture gate; see the [R1 binding](C30E_E1_R1_20261210.json) and the
consolidated ledger. Production inference source was not changed. R2, R3 and
R4 remain unauthorized; R4 is deferred to E4 by decision.

**R3b execution status (2026-12-10):** the §3.2 egress corrections were
implemented at the production timings sink, the C30d qualification workload
writer/error paths and the active process-evidence serializers, and
qualified model-free with synthetic canaries (v1 harness-dummy failure
preserved; v2 valid — see the [R3b binding](C30E_E1_R3B_20261210.json)).
Four independent-review corrections (fd-required qualification channel,
safe-fields-only evidence with in-memory comparison, type-checked enums
with fixed malformed/writer diagnostics, private process classification
with fixed-class serialization) were then implemented and qualified in
one additional authorized execution (v3 valid; v1/v2 preserved with the
original budget disclosure). R3a, R2 and R4 remain unauthorized.

**R2/R3a preparation status (2026-12-10):** under separate preparation-only
authorization (no target execution), the combined cache-restoration +
C30d accounting harness was implemented: diagnostic driver capturing
pre-store / post-restore / end65 / end66 through the actual
`q36_pcache_store`/`q36_pcache_restore`, exact byte comparator (with the
same-length negative control; safe counts are never identity), scoped
accounting reconciliation with the 57-assertion disposition enumeration,
isolated CPU/Metal diagnostic builds (ordinary preprocessed source
byte-identical to the pre-diagnostic baseline), model-free controls
(v2 valid; v1 regex harness failure preserved), and exactly ten validated
target specifications (8 cache arms + 2 cold OFF controls) with a
refusing unauthorized-run gate — see the
[R2/R3a readiness record](C30E_E1_R2R3A_READINESS_20261210.json).
Execution of any arm remains unauthorized pending independent review.

**R2/R3a review corrections (2026-12-10):** independent review confirmed six
harness defects; all were corrected without changing inference mathematics,
thresholds or historical evidence. `run_arm` now refuses to spawn on any
pre-launch problem and binds freshness/ownership/identity/aggregate-storage;
the approved relaxed pressure-aware target contract is frozen explicitly
(strict selection and native WARN/CRITICAL cannot be bypassed) with the
existing observer/process/device-error stop mechanisms; effective execution
requires CPU exclusion, Metal conservation and cold-prefill gathered D3,
complete teardown markers and real continuation events, never an IQ2 marker
alone, and warm hits cannot claim skipped prefill execution; accounting has
mandatory region coverage and expected counts with a closed Metal-bypass
allowlist (old tolerances unchanged); all 32 comparisons run immediately when
their second artifact is valid and stop the campaign on any mismatch, with
finalization requiring ten hash-bound arms; execution is bound to the reviewed
ten-spec manifest and exact order. The compile-gated teardown marker required
rebuilt isolated diagnostic binaries (ordinary preprocessed source still
byte-identical to baseline `9564cedb`). Model-free negative controls v11 are
valid (earlier failed iterations preserved) — see the
[R2/R3a review-correction readiness record](C30E_E1_R2R3A_READINESS_V2_20261210.json).
No target arm has been executed; E1 remains unqualified.

The [current ledger](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md) and
[offline applicability review](C30E_E1_OFFLINE_CLOSURE_REVIEW_20261210.md)
define what is already answered. V5's 12 arms and P2's accepted eight entries
are closed. Their missing historical measurements must not be “repaired” by
another repetition.

## 0. Required decisions before implementation

The independent reviewer must first disposition:

1. **Native correctness claim.** Accept only the named operation mathematics,
   complete checkpoint structure and bounded continuation supported by the
   retained evidence. State exactly which additional CPU state/operation
   properties R1 must close. Neither limited fixtures nor another full-model
   repeat can prove an unrestricted full-graph correctness theorem.
   No cross-engine full-model implementation or inferred error budget is
   proposed.
2. **Effective E1 profile.** Pinned CPU/Metal-requested ordinary text, CPU f16
   KV/DeltaNet, gathered D3 retained; normal speculation gate stays closed.
   Approve each off-profile/shared-API disposition in the review's master-row
   table. A linked symbol alone is not effective dispatch, but exclusion
   never waives shared admission/owner/drain.
3. **Verify/multi-worker applicability.** Original r2's positive speculative
   and OMP=6 assertions remain valid historically. Ordinary E1 OMP=1 with
   verify disabled needs explicitly narrower applicability, not falsified
   counters or a weakened old validator. If controlled Metal verification
   remains mandatory, this proposal stops at that decision: no safe
   non-bypassing target procedure is currently approved.
4. **Upper-context scope.** Decide whether E1 may be qualified only for the
   observed bounded logical-state envelope through 192 positions, or whether
   R4's specific additional checkpoint is required before E1. An allocation
   of 1,024 positions does not qualify computation at 1,024 positions.
   Deferral must be explicit, not an implicit maximum-context PASS.
5. **Future candidate identity.** Any cache capture/accounting/privacy change
   gets its own source/object/effective-environment binding and a narrow
   applicability delta against C2. Do not silently call a modified
   qualification build the frozen C2 executable. No general repeat of V5/P2
   follows from a non-arithmetic diagnostic change.

If a decision is refused or an extra public-operation row cannot be bound,
report that exact blocker. Do not automatically commission a broader suite.

## 1. Finite experiment inventory and minimum counts

Counts below are **new full-model process launches**, not already accepted
arms. Model-free executions are counted separately. Counts are not authority
or a promise the unchanged resource gates will admit the work.

| ID | Exact unresolved question | Minimum new model launches | Required changes | Objective acceptance and why retained evidence is insufficient |
|---|---|---:|---|---|
| R1a | Does the actual CPU state-transition/addressing/cache-I/O code satisfy its named equations and rollback/restore invariants on bounded known inputs? | **0**; one model-free native fixture execution | Test-only small-Model access to actual convolution/recurrence, KV indexing/grow/reuse, pin and disk-cache functions; independently specified expected states. No arithmetic reordering or new full-model engine | Exact state/metadata for hand-computable representable cases; fixed row-order/shape, no stale head/stride, complete success restore and fail-closed corrupt/mismatch/truncated cases. More general numerical claims use only a previously applicable reviewed operation criterion; otherwise remain unqualified. Existing numeric fixture seeds arrays and exports them—it never computes these transitions |
| R1b | Do changed current paired/chunked caller slices conserve terminal/publication/discard/recompute units under the already tested simulated error? | **0**; one existing combined terminal fixture execution | Rebind/rebuild only the existing model-free `test_qwen36_iq2_terminal.c` fixture and its test-hook backend against the final proposed sources; retain real/effective outcomes separately | Dense, second-GEMV, later-chunk and standalone-GEMM cases; exact existing 1/2/130 CPU-dot and 0/1/128 discarded counts, correct unpublished units, no stale consumption, once-only release and coherent metadata. Backend is source-bound today, but the old caller source is not identical. Do not rerun v6/v9 or provoke actual driver Error |
| R2 | Does an actual cold/store→disk-restore path reproduce all live state and the next ordinary steps, with both new paths repeatable? | **8**: per backend two independent cold/store and two independent restored processes | Separately reviewed cache-qualification harness/profile, restore-boundary full capture and cache-object ownership/provenance; use the real existing cache functions, not an offline injected-state substitute | Exact same-backend prefix state/logits, then route/state/logit equality at the next two ordinary steps; cold and restored repeat pairs each exact, verified hit and no prefix recomputation. V5/P2 use `PPL=1`, cache off and lack a restore-boundary capture |
| R3a | Are candidate ON counters accurate, phase-scoped and noninterfering for the approved ordinary OMP=1 CPU/Metal profile? | **2 additional**: one matched cold OFF control per backend; ON cold rows piggyback R2 | Ordinary-profile accounting applicability checker and numeric export in R2 harness; preserve existing r2 tool unchanged; positive CPU/GPU path/units map | ON/OFF cold full-state/logits/routes equality; real ON prefill/decode counters and envelope/subset/no-double-count checks, same applicable existing limits. Historical r2 is a different binary/profile; P2 never enabled C30d counters. Warm-vs-cold is **not** an instrumentation A/B |
| R3b | Do production telemetry/evidence/error/process paths emit only permitted data, including under malicious field values? | **0**; one model-free production-path integration test execution | Minimal egress allowlists/types/enums, secret-channel/process-proof and qualification-writer fixes listed in review §3.2; retain legitimate API responses | Required numeric telemetry survives, no synthetic canary bytes reach any persisted or stdout/stderr sink, unknown fields/nonfinite/types rejected, no argv/env dump or payload-derived IDs. The old filter is test-local; old six request artifacts contain payload fields. Real server startup/credentials are unnecessary |
| R4 | If larger context is an E1 prerequisite, is computation at the first declared beyond-baseline capacity boundary structurally complete and repeatable? | **0 if explicitly out of E1 scope; otherwise 4**: CPU/Metal ×2 at one new checkpoint | Freeze a distinct deterministic synthetic input/window and U=1025 checkpoint; existing logical writer if shape limits suffice, otherwise instrumentation-only capture extension and delta review | Complete logical state and exact within-backend pairs at U; no overflow/alias/old-prefix mutation or resource failure. Model-free R1 separately checks grow/copy head strides. P2 end192 cannot answer U=1025; one long checkpoint cannot qualify all positions through the engine's configured maximum |

**Recommended bounded plan if the decisions in §0 are accepted:** three
model-free fixture/integration executions plus **ten model launches**
(R2 eight + R3a two), **zero** repetitions of the closed P2 matrix.
R1a's small-Model execution may contain many enumerated assertions; it is
not a claim that one synthetic case proves all state mathematics.
If R4 is required, add exactly four launches, for a **14-launch maximum in
this proposal**. No automatic further cell is authorized if a gap remains.
All changes and executions require a separate authorization.

If the reviewer can close a row entirely from the newly bound source/evidence,
omit its experiment. In particular, R1b is only the changed-caller refresh,
not an order to repeat all older post-submit/backend/ownership controls.

## 2. R1: mathematical/state controls without a model

The fixture specification must separate:

- **Algebra and ordering:** `S_d=exp(g)S`, `delta=β(v−kᵀS_d)`,
  `S'=S_d+k deltaᵀ`, `out=qᵀS'`; causal convolution shifts oldest→newest;
  block and ordinary-row schedules consume the same ordered state.
  Hand-computable cases use post-gate values chosen to make the tested
  arithmetic exactly representable. Explicitly do not infer sigmoid,
  projection or general transcendental accuracy from those cases.
- **Actual code binding:** the fixture must enter the candidate's real
  transition code, or a test-only entrypoint proven to preserve its exact
  operations. A second copy of the implementation agreeing with itself is
  not an independent mathematical oracle.
- **Storage:** seed distinct head/position/dimension sentinels, including
  1024→1536 growth, subsequent shorter requests and unchanged old-prefix
  rows; `kv_len`, prefix length/IDs and state generation must agree.
- **Cache failure safety:** test exact restore, wrong model/shape/IDs,
  truncated payload and bad hash; a failed restore must cause complete cold
  reconstruction before any consumer can observe dirty rows. The present
  cache reader writes payloads before final hash acceptance and relies on
  its caller's cold-reset/recompute path—test that caller contract, not
  merely its return value.
- **Limits:** existing O1 still closes only its named IQ2 packed-input rows.
  For any newly required down/activation/attention/normalization claim, first
  bind an existing named operation oracle if one applies. If no applicable
  criterion/evidence exists, keep that precise claim incomplete and request
  review; do not borrow IQ2 tolerances for DeltaNet or invent a fitted bound.

No live model is necessary to check these properties; another P2 capture
cannot recover the missing per-step operands. If a proposed state test reveals
a concrete implementation defect, stop for a scoped correction proposal;
do not change inference on this authority.

## 3. R2 and R3a: one shared implementation, distinct questions

Keep the accepted cold supervision implementation untouched until a separately
reviewed cache-specific profile/harness exists. Current `PPL=1` is not a cache
restore procedure, and `c30e_qual_state` captures after a forward, not immediately
after restore. Required diagnostic changes are:

1. Use the accepted synthetic input's first 64 IDs as a **cache-specific**
   seed, then exactly two frozen teacher-forced ordinary inputs to reach
   ends 65 and 66. This is a new restoration question, not a repeat of
   P2's closed prefill64/end192 matrix or a new output-selected prefix.
2. Per backend, each of two cold processes starts with its own empty private cache
   directory. Capture complete prefix state/logits before store, call actual
   `q36_pcache_store`, then continue ordinarily twice and capture ends 65/66.
   Freeze and compare both cache objects and cold captures. The two fresh warm processes
   call actual `q36_pcache_restore`, prove an exact 64/64 hit and zero prefix
   forward, capture complete restored state/logits, then consume the same
   two ordinary inputs.
3. The restore schema must represent K/V, rec/conv, logical positions,
   prefix/generation and cached logits explicitly. A cache does not retain
   prefix routing records: do not fabricate them or relax the cold format
   to hide missing coverage. Compare actual routes for the newly executed
   continuation rows only.
4. Exact same-backend cold/restored equality and exact warm1/warm2 equality;
   ordered input positions and one publication per consumed output; no
   stale/rejected state; cache object immutable across warm readers.
   All paths remain ordinary (`lookup/MTP/forced verify` off).
5. Enable candidate C30d profiling for these eight runs. Reconcile actual
   prefill/decode and cache stages independently; cache-hit skipped prefill
   must be explicitly absent, not called successful D3. Export a phase-
   aligned top-level ledger and its router/shared/hold/inner subsets.
   For Metal, reconcile typed GPU work plus CPU work rather than demanding
   generic CPU hook counts for commands that bypass those loops.
6. R3a adds one **cold OFF** run per backend, identical to its R2 cold ON
   run except the profiling switch and fresh private paths. This isolates
   instrumentation noninterference; it is not an overhead benchmark or a
   warm-vs-cold timing comparison. Do not rerun the old six-request C30d
   workload or a full r2 service cycle.

Minimum order after privacy/safety qualification: for each backend, cold
OFF control, cold ON/store #1, cold ON/store #2 in a distinct empty cache,
warm ON #1, warm ON #2. That is five processes per backend, ten total.
The profiling-OFF run cannot substitute for a same-configuration cold ON
repeat. Both new cold/store and restored paths retain the existing exact
repeatability criterion; old cache-disabled P2 captures cannot stand in for
these new cache-enabled cold/store captures.
Retain both backend identities independently.
Qualification compares private raw numerical captures only inside the
approved gated-evidence exception; ordinary production telemetry contains
no prompt/completion/state payload.

The scope-specific accounting record must enumerate each old r2 assertion
as `applies and passes | excluded with reviewer reason | incomplete`.
Do not change its old `EPS`, serial/parallel bookkeeping limits or residual
rules. Single-worker and disabled-verify cases must not be presented as a
new 57/57 result. Original-region host wall accounting is not GPU occupancy,
per-kernel attribution or clock correlation.

## 4. R3b: privacy before any new data-producing execution

Apply only the egress corrections named in the offline review, then exercise
the real production writer, qualification-client writer, error formatter and
process-evidence serializer with **synthetic** nested request/reply, path,
header, credential-like and identifier canaries.
No real retained credentials or user content is needed. Importing a pure
schema helper is insufficient: call the production paths that persist or
print. Test success, HTTP/parser/I/O failure and unknown-key/type/nonfinite
cases; verify deterministic fixed-code failure output and preserved required
numeric accounting fields.

Do not emit source payloads or retained credentials in the test report.
Do not retroactively sanitize, delete or publish the original private r2
evidence. Credential rotation/access control is a separate owner action.
No live server, reference model or full target is required for these tests;
the ten R2/R3a launches later supply real candidate telemetry through the
already qualified sink.

## 5. R4: appropriate upper-context E1 scope

The smallest default is a reviewer-recorded **bounded E1 claim**, not an
assertion of untested upper-context support. Larger-context performance,
placement/observer overhead and worst-case capacity claims belong to later,
separately authorized evaluation unless explicitly required for E1 safety.
Any context restriction needed to enforce the approved deployment envelope
must itself be specified and reviewed; this document does not implement one.

If upper-context correctness remains an E1 prerequisite, propose only the
single new U=1025 cell: a frozen 1024-input parallel prefill plus an ordinary
next input, CPU/Metal ×2, exact complete capture and repeat pairs. This is a
structural/continuation boundary observation, **not** maximum-8192 coverage
or a repeat of P2. Source/fixture R1 tests grow/copy separately; starting a
fresh 1280-position allocation must not be described as observing a live
1024→1536 resize.

Before authority to run U, compute exact capture size, storage reserve,
bounded resource plan and anticipated duration from existing evidence.
If the unchanged timeout/admission cannot defensibly admit it, leave the
row blocked or accept the explicitly bounded scope; do not conduct timing
trials, grow thresholds or keep trying longer inputs.

## 6. Common acceptance, preservation and final review

Native model-free fixtures retain their separately established fixture gate
(admission indicator ≥40%, swap ≤3,400 MiB; stop below 20%, swap growth
>256 MiB, missing readings or 30 seconds). No fixture or target limit is
increased to make a proposed test complete.

Every separately authorized future target uses the corrected frozen relaxed
native-pressure contract, live sysctl/dispatch union, five-second WARN,
latched CRITICAL, unchanged swap-growth/absolute/free/timeout thresholds,
one owned model process group, immediate isolation/storage/identity checks,
affirmative observer and process cleanup, fresh paths and dependency ledger.
Cache-specific adaptation cannot silently disable any gate.

Stop the entire finite procedure on the first admission, safety, mathematical,
capture, repeatability, privacy or accounting failure. Preserve observations
and distinguish resource behavior from inferred cause. No recovery cycle,
alternative prefix search or new tolerated mismatch follows automatically.

Completion delivers per-row criterion/evidence/candidate/disposition, explicit
scope exclusions and real-driver-error limitation, candidate applicability
of every change, and an independent `qualified|failed|incomplete` E1 decision.
No service needs to be started or displaced for the proposed CLI/model-free
route, so no new production restoration cycle is introduced.
**No E2/C31 work is included. Stop now for independent review and separate
authorization; E1 is not qualified by this proposal.**
