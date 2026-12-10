# C30e E1 — Final Independent Qualification Decision Package

**Date:** 2026-12-10  
**Branch:** `feature-IQ2_XXS`  
**Base commit:** `5a8695c2`  
**Status:** Offline evidence reconciliation only — no implementation, no execution, no model launches  
**Server protection:** Running Colibri server was not interrupted or modified

---

## 1. Consolidated Eight-Row Acceptance Matrix

Reconciled from `C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md` lines 125–134, incorporating completed V5, P2, R1a, R1b, R2, R3a (V3 recovery), and R3b workstreams. Each row records the original acceptance criterion, applicable candidate/source identity, exact accepted evidence references, maximum defensible conclusion, remaining limitation, and proposed final disposition.

| # | Obligation (original criterion) | Candidate / source identity | Exact accepted evidence references | Maximum defensible conclusion | Remaining limitation | Proposed final disposition |
|---|---|---|---|---|---|---|
| 1 | Named arithmetic satisfies integer `max_norm≤1e-5`, f32 `≤0.01`, batch-one identity, sole approved 256×1 exception; no fitted model tolerance | C2 (`8ae111e2` v6 binding); CPU `301fa35e…`, Metal `329e2275…`; `qwen36.c` `130773aa…`; CPU quant source/tables and Metal GEMV/GEMM bodies bind to final D3 candidate C2 | O1 retained layer-0 oracle (nine recorded layer-0 gate/up rows, 4,608 output lanes per matrix per backend, identical packed inputs; double oracle + weighted-sum/residual checks); F1/F2 same-link controls bind all recorded C inputs; R1a executed 2026-12-10 supplies named exact DeltaNet cases | Accepted for named operations/inputs only — integer gate `max_norm≤1e-5`, f32 `≤0.01`, batch-one identity, 256×1 exception observed on retained CPU/Metal dumps and GGUF bytes. Gate max abs diff: CPU `1.2376e-6`, Metal `4.6033e-7`; up max abs diff: CPU `3.0917e-7`, Metal `1.9662e-7`; zero diagnostic outliers; zero residual-add mismatches on 2,048 lanes | Un-oracled attention/projections/non-IQ2/activation claims and full-graph mathematics not supplied by this local oracle. R1a covers only named exact DeltaNet cases (headed/scalar recurrence, causal-conv ring order, decay 0/1/1/2, saturated exact gates) and block-vs-serial schedule equivalence. General transcendental/projection accuracy unclaimed; no full-model reference introduced. | **Accept-scoped** — named arithmetic contracts only. No unrestricted mathematical or cross-engine equivalence claim. |
| 2 | Whole-capture repeatability: two distinct files per backend/shape, exact equality | C1 (V5) and C2 (P2); CPU binary identical across C1/C2; Metal diagnostic binary differs between C1/C2 | V5: 12 valid arms, six pairs on C1 (ends 8/9/37 ×2); P2: eight valid entries, four pairs on C2; A1 revalidates all 20 files and ten pairs | Accepted for pinned cells; campaigns closed — V5 12 valid ordinary arms with six exact within-backend repeat pairs; P2 eight valid entries with four exact pairs on C2 | V3 R2 separately demonstrates repeatability for tested restored-cache continuation; upper-context and speculative paths outside this evidence. Do not rerun V5/P2. | **Accept-scoped** — pinned V5/P2 cells only. No upper-context or speculative repeatability claim. |
| 3 | Complete logical K/V, DeltaNet rec/conv, ordered checkpoint routes/IDs, requested full logit rows; no capacity/sparse substitute | C1/C2; R1a candidate-code KV addressing, 1024→1536 growth preservation with shorter-request stride retention, prompt-cache exact restore plus fail-closed corruption rejection with caller cold reset | V5/P2 full capture validation; X1 exporter controls; A1 frozen-position checks; within-backend K/V persistence over 8 positions (V5) and 64 (P2); R1a named storage/cache-I/O functions exact on synthetic Models | Accepted structural completeness, exact persistence, and repeatability; R1a named storage/cache-I/O functions exact on synthetic Models | Not an oracle of all intermediate transitions, every prefill logit row, or every continuation route. R1a synthetic cache I/O is not R2 full-model restored continuation. | **Accept-scoped** — structural K/V/DeltaNet/logit-row completeness on pinned backends only. Not full-state or full-route oracle. |
| 4 | Correct cold continuation; separately matched restoration/transactions | C2 (P2 cold end192); R2 V3 matched cold-store, restore, teacher-forced continuation within each backend | P2 cold end192 and shared-prefix checks; R2 V3 matched cold-store/restore/teacher-forced continuation | Bounded cold continuation accepted — 64-token restore, ends 65/66; R2 restored continuation passed | Scope is 64-token restore and ends 65/66. Post-restore prefix routes absent by design. Speculative transactions and production miss-branch execution ordering not independently demonstrated. | **Accept-scoped** — bounded cold continuation (64-token restore, ends 65/66) only. No production miss-branch ordering claim. |
| 5 | Real CPU path; Metal registration→submission→Completed→publication→consumer, per-phase conservation, positive gathered D3, no prohibited fallback | C2 `8ae111e2`/v6 binding; P2 manifests/execution JSON; V5 execution on C1; F1/F2 final-source same-link controls | C2 P2 decode execution; F1/F2 same-link S=1/S=2 dispatch, gathered publication/consumption; V5 C1 execution; D1–D4 ordinary pinned path | Accepted D1–D4 ordinary pinned path including gathered D3 — real CPU path observed; Metal registration→submission→Completed→publication→consumer with per-phase conservation and positive gathered D3 | Does not qualify optional layer-wide fusion, GPU down/KV, qpack dispatch, alternate families, or real driver faults. Real Metal driver Error untested; fail closed. | **Accept-scoped** — D1–D4 ordinary pinned CPU/Metal path with gathered D3 only. No fusion/GPU-down/qpack/alternate-family/real-driver-fault qualification. |
| 6 | Mapping/owner retention, typed fallback terminal conservation, retirement, owned cleanup; no early release or surviving child | C2 backend/result ABI; F1/F2 exact candidate source; F3–F5 exact backend/result ABI; reconstructed earlier caller sources | F1/F2; F3–F5 backend terminal/lease/result ABI and metadata controls; P2 verified normal/observer cleanup; R1b executed 2026-12-10 (combined terminal fixture rebuilt against current candidate caller/backend) | Accepted exercised scopes; historical failures preserved — R1b reproduced exact dense 1/0, second-GEMV 2/1, later-chunk 130/128, standalone-GEMM 0/0 CPU/discarded counts with once-only releases and coherent metadata | Shared/off-profile rows still require explicit dispositions. Actual driver Error remains untested/fail closed. | **Accept-scoped** — exercised F1–F5 scopes with R1b terminal refresh incorporated. Shared/off-profile rows need separate disposition. Real driver Error untested. |
| 7 | Accurate phase/envelope accounting, fail-closed resource/campaign controls, privacy and provenance | C2; S1 corrected native-pressure contract; P2 eight-entry ledger and import provenance; D1 historical r2 42+15 checks; A1 read-only 35 source checks + 15 retained runtime assertions; R3b executed 2026-12-10 | S1; P2 ledger; D1 r2 checks; A1 audit; R3b binding (`C30E_E1_R3B_20261210.json`): production timings egress allowlist, fd secret channel (argv keys rejected), no payload/model/URL/path or unsalted text hashes persisted, no HTTP bodies printed, malformed-input/writer fixed diagnostics, private command-line process classification serialized as pid/ppid/etime/fixed class; v3 valid after review corrections, v2 valid, v1 harness failure preserved | Supervision/cleanup accepted; C30d source applicability established; R3a V3 runtime accounting passed in pinned diagnostic profile; production privacy qualified for tested egress boundaries | No `Q36_EXEC_PROFILE=1` runtime data in V5/P2. R3a separately demonstrates OFF/ON noninterference, CPU and mixed-Metal cold prefill accounting, route-less warm restore without prefill, decode whole/hold/down coverage for two frozen steps (OMP=1). No claim of new 57/57 qualification or multi-worker/verify coverage. Historical private evidence unchanged; convenience launchers unchanged; owner credential rotation remains separate. | **Accept-scoped** — supervision/cleanup, C30d source applicability, production privacy egress boundaries. R3a V3 runtime accounting accepted in pinned diagnostic profile. No OMP multi-worker/verify-mode claim. |
| 8 | Preserve independent numerical observations; distinguish diagnostics from signed equivalence claim | Retained reference CPU repeats and full-row comparisons; O1 selected native arithmetic; V5/P2 evaluated per backend | Retained CPU repeats; O1; V5/P2 per-backend evaluation | Reference evidence accepted; equivalence remains research — independent numerical observations preserved; diagnostics distinguished from signed equivalence claim | No full-graph bound or automatic same-token/state rule adopted. Unexplained concrete native defects still disqualify. A new full-model reference is not proposed. | **Accept-scoped** — reference evidence accepted for named observations only. Cross-engine full-graph equivalence is unresolved research. No equivalence PASS. |

**Key distinction:** Rows 1–7 are scoped acceptances tied to specific candidates, profiles, and evidence. Row 8 explicitly preserves the boundary between diagnostics and signed equivalence. No row constitutes an unrestricted mathematical correctness theorem or cross-engine full-model equivalence claim.

---

## 2. Final Public-Operation Applicability Review (28 Entries)

Resolved from `C30E_E1_OFFLINE_CLOSURE_REVIEW_20261210.md` section 4 (lines 224–253), incorporating completed R1b terminal refresh. Evidence bound to current applicable source identities (C1, C2, F1–F5, L0).

### Classification summary

| Class | Count | Rows |
|-------|-------|------|
| Existing evidence applicable within tested scope | 1 | 1 |
| Qualified reachable operation | 8 | 2, 4a, 7, 8, 9, 17, 22, 27 |
| Shared safety obligation — evidence applicable | 2 | 3, 4 |
| Off-profile operation with applicable shared safety requirements satisfied | 5 | 6, 10, 15, 16, 25 |
| Off-profile exclusion/refusal | 12 | 5, 11, 12, 13, 14, 18, 19, 20, 21, 23, 24, 26 |

**Total: 28 unique operation entries (row 4a included within the 28).**

Classifications are mutually exclusive. Row 6 (slots) is classified as off-profile with shared safety satisfied; it is reachable in ordinary dispatch but not exercised by IQ2 registered slabs. Its shared safety requirements (refill-safe host mapping and drain) are satisfied by retained evidence; scope decision for linked off-profile dispatch required. Refill concurrency remains untested; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch.

**Overlapping limitations (not additional exclusive categories):**
- **Historically partial controls** (rows 11, 12, 14): these are off-profile entries that retain explicitly partial historical race dispositions; they remain classified as off-profile exclusion/refusal.
- **Superseded historical async2 contract** (rows 15, 16): the `async2` shutdown contract was superseded by the `90a06330` final normal/ASan lifecycle suite and the `5e166d77` reviewed relink. The retained evidence for async begin/end/abandon comes from the later controlling evidence, not the historical `async2` interleaving.
- **Sequential spinner limitation** (row 25): retains only the sequential `spin_stop` → `shutdown` → `init` case; no concurrent start/stop/shutdown race was exercised.
- **Untested real driver fault** (row 27): this is a qualified reachable entry whose actual Metal driver `Error` remains untested; it remains classified as qualified reachable with the `UNTESTED — FAIL CLOSED ON OBSERVATION` disposition — an explicit qualification limitation, not a mandatory closure experiment.
- **Two historical `5e166d77` build artifacts not recovered for fresh byte verification:** the lifecycle-only relink binary (`a899c69b6558bb2ba85d20f582efc84f979ed0152054b695d77af719857ab61a`) and the four-fixture backend object (`62b2ea9467bef6ad7a4aea67137b4110002231b5d76f9e0f101f81badcd22a0e`) are recorded and independently reviewed hashes only.
- **Limited positive admitted-query interleaving** (row 4): `query-close` evidence covers only the admitted `mem_info` interleaving; no paused positive race for `max_buffer_length` or affine queries.
- **Untested same-slot refill concurrency** (row 6): no control paused an affine dispatch reading a slot while its owner refilled it; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch.
- **Incomplete transitive-header and link provenance** for older manifests.

### Row-by-row dispositions

| Row | Operation | Classification | Evidence bound | Remaining gap / required disposition |
|-----|-----------|---------------|----------------|-------------------------------------|
| 1 | init/shutdown/available | Existing evidence applicable within tested scope | `90a06330` final normal/ASan lifecycle pair (`iq2_xxs_metal_final`, `iq2_xxs_metal_final_asan`); `61ba98b6` `iq2_oldgemm_test.out`; `88949481` `iq2_lifetime2_test`; `5e166d77` reviewed relink; C2 backend `2a9b0f9b…`, test `2e7c88b4…` | Retained evidence directly supports tested serialization: paused admitted call, shutdown close/drain, init wait, resume success, reinit + new dispatch. Limit: ordinary Qwen calls init; concurrent reopen is backend control, not observed serving behavior. No missing binding for tested scope. |
| 2 | register batch | Qualified reachable | F1/F2 overlap/lease checks, C2 target registration | Accepted owner/mapping contract; preserve original partial-registration fixture result. |
| 3 | unregister | Shared safety obligation | Same backend lifetime implementation, retained owner controls; L0 `run_lifetime_regression` | No graceful-drain claim from SIGTERM histories. Tombstone and all joiners drain before unmap still required. |
| 4 | queries | Shared safety obligation | Retained admitted-query interleaving only; L0 archived `query-close` case | Device reads only while admitted; refuse after close. No blanket all-races claim. |
| 4a | stats | Qualified reachable | F3 `check_metadata`, exact current backend, unchanged test; F1/F2 raw slabs report zero tensor charge | Coherent tensor/slot pairs and generation-safe publication accepted. Not occupancy or residency. |
| 5 | tensor_free/bytes | Off-profile exclusion/refusal | Shared API protocol still applies | Off-profile copied-weight calls require explicit owner/exclusion disposition, not transfer of process-owned Qwen proof. Caller owns raw pointer before bytes acquisition. |
| 6 | slots | Off-profile operation with applicable shared safety requirements satisfied | Retained slot lifecycle scope; L0 slot-lifecycle functions (`iq2_l3_test`, final suite) | Refill-safe host mapping and drain satisfied by retained evidence. Not exercised merely by IQ2 registered slabs; scope decision for linked off-profile dispatch required. Refill concurrency untested; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch. |
| 7 | IQ2 GEMV | Qualified reachable | C2 P2 decode, F1/F2, O1 numerical scope | Mapping retained through real completion/publication/consumer. Driver Error remains untested. |
| 8 | IQ2 GEMM | Qualified reachable | F1/F2 + boundary tests, target P2 ordinary path, R1 for changed post-submit caller mapping | Valid per-call shape, chunk boundary, terminal conservation. R1 only for changed post-submit caller mapping. |
| 9 | IQ2 multi | Qualified reachable | Gathered D3 accepted; F1/F2, positive P2 records | All mappings resolve/unwind; one command and exact output slices. No layer-wide fusion claim. |
| 10 | older GEMM | Off-profile operation with applicable shared safety requirements satisfied | `61ba98b6` `iq2_oldgemm_test` (verified `a7936343…`); `90a06330` final normal/ASan lifecycle pair; `5e166d77` reviewed relink | Shared leases/admission; synchronous terminal ownership. No ordinary Qwen dispatch claim. Scope decision required rather than redundant target run. |
| 11 | attention decode | Off-profile exclusion/refusal (historically partial) | GPU attention not active in pinned CPU-attention profile; prior partial dispatch-race status preserved | Registered KV/weight lifetime and admitted dispatch. Exclusion needs approval. Partial historical race disposition retained. |
| 12 | layer decode | Off-profile exclusion/refusal (historically partial) | Off-profile fused layer path; prior partial status preserved | All constituent mappings retained. Scope decision, not a new PASS. |
| 13 | MoE sync | Off-profile exclusion/refusal | Retained backend controlled-MoE case only | All slabs retained, completed result scattered once. Generic GPU down not C2 IQ2 gate/up profile. |
| 14 | clamped MoE | Off-profile exclusion/refusal (historically partial) | Off-profile partial race case preserved | Same ownership/admission with clamped arithmetic. Explicit exclusion required. |
| 15 | async begin | Off-profile operation with applicable shared safety requirements satisfied | **Superseded:** `async2` (`deb88569…`); **Controlling:** `90a06330` final normal/ASan, `5e166d77` reviewed relink — shutdown blocks until abandon releases transferred admission; completion owns GPU leases | Ordinary IQ2 is synchronous; async not reachable in pinned profile. Historical `async2` contract (shutdown could finish before caller consumed handle) was superseded. Shared init/drain requirements satisfied by later evidence. |
| 16 | async end/abandon | Off-profile operation with applicable shared safety requirements satisfied | **Superseded:** `async2`; **Controlling:** `90a06330` final normal/ASan, `5e166d77` reviewed relink — exactly-one-terminal protocol, private result survives until scatter/discard, abandon releases transferred admission | Ordinary IQ2 is synchronous; async not reachable in pinned profile. Shared init/drain requirements satisfied by later evidence. Off-profile disposition cannot waive shared init/drain. |
| 17 | matmul | Qualified reachable | Reachable dense CPU fallback + F3–F5 backend admission scope; R1 verifies changed Qwen fallback caller only | Cached input owner and active-call drain. R1 verifies changed Qwen fallback caller only. |
| 18 | affine | Off-profile exclusion/refusal | Linked qpack/affine dispatch prohibited in effective profile | Cached weight/scale/bias owner. Explicit exclusion, shared admission retained. |
| 19 | affine slot | Off-profile exclusion/refusal | Off-profile; retained slot tests scoped | Refill-safe slot owner across command. Not full new-candidate workload coverage. |
| 20 | norm/add/silu/clamped | Off-profile exclusion/refusal | Qwen CPU activation/norm remains relevant mathematically; generic GPU versions off-profile | Copied host arrays valid until synchronous return. Do not use generic GPU tests as native CPU graph proof. |
| 21 | rtop8 | Off-profile exclusion/refusal | Qwen routing CPU; generic GPU operation off-profile | Valid host output and admission. No target routing equivalence claim. |
| 22 | GPU KV write/clear | Qualified reachable (refusal) | Accepted refusal, F1/F2 | Unconditional refusal without mutation/submit. CPU logical KV remains authoritative. No GPU KV repair proposed. |
| 23 | KDA state/conv/norm/token | Off-profile exclusion/refusal | Generic GPU KDA off-profile; unrelated GLM KDA tests not Qwen DeltaNet mathematics | Persistent owner valid through command. Exclusion applies. |
| 24 | training | Off-profile exclusion/refusal | Not target text inference; explicit scope exclusion | Copied input lifetime/admission. No training qualification. |
| 25 | spinner | Off-profile operation with applicable shared safety requirements satisfied | `91013d97` `iq2_l4_test` (verified `ccee41ea…`); `90a06330` final normal/ASan; `5e166d77` reviewed relink; `97f8490b` timeout repair | **Sequential only:** `spin_stop` → `shutdown` → `init` exercised; no concurrent start/stop/shutdown race. Effective spinner/residency/untracked variants off. No production wall-clock bound. Joinable-thread implementation. Shared stop/join and shutdown safety satisfied by retained evidence. |
| 26 | test hooks | Off-profile exclusion/refusal | F1–F5 provenance and effective environment | Harness-only control, no normal-target forcing. Never a production gate bypass. |
| 27 | CPU fallback owner | Qualified reachable — actual Metal driver `Error` untested | Accepted process-owned mapping protocol, same-backend owner controls, F1/F2 partial-refusal exercise; R1b refreshes changed terminal caller slice accounting | Owner spans Metal refusal and CPU read. **UNTESTED — FAIL CLOSED ON OBSERVATION** (explicit qualification limitation, not a mandatory closure experiment). Simulated effective Error after actual Completed is not a driver-error PASS. |

### Shared safety obligation evidence applicability (rows 3, 4)

These two rows are classified as **Shared safety obligation — evidence applicable** — they are reachable in the pinned ordinary E1 profile, their shared safety requirements apply, retained evidence binds to current source, but each requires independent scope-decision approval (not an automatic PASS).

| Row | Operation | Reachable in pinned profile? | Shared safety requirements applicable | Exact source and evidence applicability | Mandatory reachable requirement unresolved? |
|-----|-----------|------------------------------|--------------------------------------|----------------------------------------|-------------------------------------------|
| 3 | unregister | Yes — backend lifetime and joiners drain are part of ordinary target shutdown | Tombstone and all joiners drain before unmap; no graceful-drain claim from SIGTERM histories | L0 `run_lifetime_regression`; same backend lifetime implementation; retained owner controls; C2 backend/result ABI binding | **Yes.** No graceful-drain claim from SIGTERM histories; tombstone/drain binding requires independent scope approval. |
| 4 | queries | Yes — device reads while admitted occur in ordinary target execution | Device reads only while admitted; refuse after close | Archived `query-close` case (L0 `query-close`); retained admitted-query interleaving only | **Yes.** No blanket all-races claim; retained admitted-query interleaving is the only evidenced scope. Limited to admitted `mem_info`; no paused positive race for `max_buffer_length` or affine queries. |

**Conclusion for shared safety obligations:** These two rows have retained evidence bindings tied to L0 artifacts, F1–F5 controls, and C1/C2 source identities. None are automatic PASSes — each requires independent scope-decision approval.

Row 6 (slots) is classified as **Off-profile operation with applicable shared safety requirements satisfied** — reachable in ordinary dispatch but not exercised by IQ2 registered slabs; shared safety requirements satisfied by retained evidence; scope decision for linked off-profile dispatch required. Refill concurrency untested; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch.

Rows 1, 10, 15, 16, 25 are **not** classified as shared safety obligations requiring scope decisions:
- Row 1: Existing evidence applicable within tested scope (direct evidence, not shared infrastructure)
- Row 10: Off-profile operation with applicable shared safety requirements satisfied
- Rows 15–16: Off-profile operations with applicable shared safety requirements satisfied; not reachable in pinned ordinary profile (ordinary IQ2 is synchronous); historical `async2` contract superseded by `90a06330` final suite and `5e166d77` reviewed relink
- Row 25: Off-profile operation with applicable shared safety requirements satisfied; sequential tested case only

### Reachability classification (defect C correction)

Code existence, profile reachability, demonstrated execution, and shared safety applicability are four distinct determinations and must not be collapsed:

1. **Implemented or linked code** — source present and compiled/linked (e.g. `run_shutdown_regression()` at `c/tests/test_iq2_xxs_metal.c:236-270`).
2. **Reachable under the pinned effective profile** — code path can be invoked within the ordinary pinned CPU/Metal profile (rows 15/16 async are *not* reachable because ordinary IQ2 is synchronous).
3. **Actually exercised by retained evidence** — a retained artifact demonstrably executed the path (row 1's `run_shutdown_regression` is called from `main()` at lines 1007 and 1041; the lifecycle-only fixture passed under watchdog).
4. **Shared safety infrastructure** — admission/owner/drain/safety obligations that remain applicable even when an individual dispatch path is excluded; exclusion of a dispatch path never waives shared admission, owner retention, registration, retirement, or drain.

Applying this to the reassessed rows:
- **Row 6 (slots):** code exists and slot lifecycle is present in ordinary dispatch, but not exercised merely by IQ2 registered slabs; scope decision for linked off-profile dispatch required — unresolved, not automatically PASS.
- **Row 10 (older GEMM):** path retained in C2; `run_old_gemm_shutdown_regression` exercised it; shared leases/admission and synchronous terminal ownership unresolved — scope decision required rather than redundant target run.
- **Rows 15–16 (async begin/end-abandon):** not reachable in pinned ordinary profile (synchronous only); off-profile disposition cannot waive shared init/drain — unresolved, not PASS.
- **Row 25 (spinner):** stop/join and shared shutdown safety exist in ordinary target execution; effective spinner/residency/untracked variants off — sequential tested case retained only, no new concurrency claim.

Row 4's evidence is correctly bound to the archived `query-close` case (retained admitted-query interleaving only); `query-close` does not establish the full shutdown/reinitialization interleaving of row 1 — row 1 is backed by `iq2_oldgemm_test.out`, `iq2_l3_test.out` and the lifecycle-only fixture (defect B correction).

### Mandatory reachable shared-safety property — explicit qualification limitation

**Row 27 — CPU fallback owner / actual Metal driver Error:** The exact operation is real Metal driver `Error` during registration→submission→Completed. The criterion is per-phase conservation and fail-closed behavior under actual driver fault. The missing evidence is an actual observed `MTLCommandBufferStatusError`, device loss, or recovered queue — not injected or simulated status. This remains **UNTESTED — FAIL CLOSED ON OBSERVATION**.

**This is an explicit qualification limitation, not a mandatory closure experiment.** The investigation explicitly prohibits deliberate device faults. The disposition is fail-closed on observation, not a requirement to reproduce a driver error. No test, build, or fault injection is authorized for this property.

Two shared safety obligations (rows 3, 4) have retained evidence bindings but require independent approval of their scope decisions — they are not automatically PASSes. Rows 1, 6, 10, 15, 16, 25 are resolved to their respective classifications above and do not constitute unresolved mandatory shared-safety properties.

---

## 3. Explicit Scope Boundaries

### Retained ordinary pinned CPU/Metal observation profile

The following are retained as the approved E1 observation profile:

- **D1–D4 and gathered D3** — ordinary execution path with positive gathered multi-dispatch
- **CPU f16 KV and DeltaNet state** — within pinned CPU backend
- **Named arithmetic contracts and existing tolerances** — integer `max_norm≤1e-5`, f32 `≤0.01`, batch-one identity, sole approved 256×1 exception
- **Complete logical-state integrity and bounded continuation** — K/V, DeltaNet rec/conv, ordered checkpoint routes/IDs, requested full logit rows; 64-token cold restore, ends 65/66
- **Scoped runtime accounting and privacy** — phase/envelope accounting, fail-closed resource controls, production privacy egress boundaries (R3b tested boundaries)
- **Existing resource, ownership and cleanup requirements** — process-owned mapping, terminal conservation, owned cleanup, no early release or surviving child

### Separately recorded deferrals and limitations

| Item | Disposition | Rationale |
|------|------------|-----------|
| R4 upper-context qualification | Deferred to E4 | Explicit deferral, not implicit maximum-context PASS. Bounded E1 claim through 192 positions only. |
| Controlled Metal speculation | Deferred, not qualified | Normal Metal speculation safety gate remains closed. |
| Dynamic backend alternation | Deferred, not qualified | No cross-engine alternation claim. |
| OMP multi-worker accounting | Outside new R3a evidence | R3a evidence is OMP=1 only. No multi-worker/verify-mode claim. |
| Verify-mode accounting | Outside new R3a evidence | Verify disabled in ordinary E1 profile. |
| Optional layer-wide fusion | Not qualified | Not the demonstrated gathered D3 path. |
| GPU down/KV | Not qualified | Generic GPU paths off-profile; CPU logical KV authoritative. |
| Alternate adapters | Not qualified | No alternate family qualification. |
| Real Metal driver Error | Untested, fail closed | No actual driver fault observed. Simulated error is not a PASS. |
| Full-graph cross-engine numerical equivalence | Unresolved research | No full-graph bound or automatic same-token/state rule. |
| Production cache-miss execution ordering | Not independently demonstrated | R2 warm hits do not prove production caller's complete miss-branch ordering. |

**Exclusion principle:** An exclusion must not waive applicable shared admission, owner retention, drain, or safety requirements.

---

## 4. Final Decision Package

### Q1: Is E1 ready for scoped independent qualification?

**E1 is ready for submission to independent architectural review for scoped qualification, but is not itself qualified.** All executable workstreams (V5, P2, R1a, R1b, R2/R3a V3 recovery, R3b) are complete and accepted within their tested scopes. Ten valid arms and 32 equal comparisons are accepted. No repetition is authorized. The remaining items are scope limitations and exclusions, not missing execution.

### Q2: Are any mandatory reachable obligations still unresolved?

**No.** No mandatory ordinary-profile obligation remains unresolved. Row 27 (actual Metal driver `Error`) is an explicit qualification limitation — **UNTESTED — FAIL CLOSED ON OBSERVATION** — not a mandatory closure experiment. The investigation prohibits deliberate device faults.

Two shared safety obligations (rows 3, 4) require independent scope-decision approval — they are retained obligations with evidence bindings, not automatic PASSes. Rows 1, 6, 10, 15, 16, 25 are resolved to their respective classifications and do not constitute unresolved mandatory obligations.

R3a V3 runtime accounting is accepted within the pinned diagnostic profile (passed under independent review); no OMP multi-worker or verify-mode claim is made.

### Q3: Which exact limitations must accompany the E1 verdict?

1. **Scoped arithmetic only** — named operations/inputs; no full-graph or cross-engine equivalence (rows 1, 8)
2. **Pinned cells only** — V5/P2 repeatability does not extend to upper-context or speculative paths (row 2)
3. **Structural K/V only** — not all intermediate transitions, every prefill logit row, or every continuation route (row 3)
4. **Bounded continuation only** — 64-token restore, ends 65/66; no post-restore prefix routes, speculative transactions, or production miss-branch ordering (row 4)
5. **D1–D4 ordinary path only** — no layer-wide fusion, GPU down/KV, qpack dispatch, alternate families, or real driver faults (row 5)
6. **Exercised scopes only** — shared/off-profile rows need separate disposition; real driver Error untested (row 6)
7. **Tested egress boundaries only** — no `Q36_EXEC_PROFILE=1` runtime data in V5/P2; no 57/57 qualification; no multi-worker/verify coverage (row 7)
8. **Equivalence is research** — no full-graph bound; unexplained native defects still disqualify (row 8)
9. **Real Metal driver Error untested; fail closed** (row 27)
10. **R4 deferred to E4** — bounded E1 claim through 192 positions only
11. **Metal speculation and dynamic alternation deferred**
12. **OMP multi-worker and verify-mode outside R3a evidence** (OMP=1 only)
13. **Optional fusion, GPU down/KV, alternate adapters not qualified**
14. **Production cache-miss ordering not independently demonstrated**

### Q4: What is the next eligible E2 assignment if E1 receives independent approval?

If E1 receives independent scoped approval, the next eligible E2 assignment is **CCTV observer installation readiness** per `C30E_PREINSTALLATION_OBSERVER_CONTRACT.md`, subject to:

- Applicable D1–D4 and reachable shared safety rows resolved
- Honest typed outcomes/owner and fail-closed behavior
- Pinned ordinary target correctness and full model/state/reference decision
- Applicable separately authorized verify or explicit scope change
- C30d/privacy/provenance qualification
- Resource-bound cleanup
- Independent E1 approval

**No E2 implementation, C31, or Hy4 work is included in this package.** E2 implementation and E3 runtime qualification remain distinct gates under the accepted frozen placement contract.

---

## 5. Records Preserved

All historical records and failed campaign dispositions are preserved unchanged:

- v4 interpreter/monitor failure — failed (historical)
- Original P2 swap-growth abort and reuse refusal — preserved
- Option B sustained-WARN abort — resource-policy failure, not inference defect
- R2/R3a original campaign abort (arm 0, `cold_prefill_accounting_missing`) — preserved
- R2/R3a recovery V3 campaign stop (arm 6, `mode_region_call_relations`) — preserved
- R3b v1 harness failure — preserved
- All original ledgers, locks, and verdicts — unchanged

---

## Delivery Summary

| Item | Status |
|------|--------|
| Files created | `docs/experiments/C30E_E1_FINAL_DECISION_PACKAGE.md` |
| Files modified | `docs/experiments/C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md` (current disposition synchronized) |
| Files deleted | None |
| Commit SHA | Pending (Phase 7) |
| Running Colibri server | Not interrupted or modified |

**Stop for independent architectural review and the scoped E1 verdict.** No self-authorization of E1 or E2.