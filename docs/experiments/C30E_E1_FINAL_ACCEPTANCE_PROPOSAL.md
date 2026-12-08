# C30e E1 — proposed final native acceptance matrix (for independent review)

**Status: proposal, not approval.** E1 remains **unqualified**. No Colibri
target launch, inference-service start, capability enhancement, E2 or C31 is
authorized here. The [master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) governs
safety and authority; the CCTV placement and preinstallation observer contract
remain frozen. This proposal reuses the [12 v4 specs](C30E_E1_TARGET_EXECUTION_PREPARATION.md#4-bounded-initial-ordinary-campaign-12-proposed-zero-authorized),
the gated diagnostic binaries, the supervised runner and accepted evidence.
It does not waive any correctness or safety obligation.

**Architectural position.** Colibri is an independent inference engine;
llama.cpp is an independent comparative implementation, not an absolute
mathematical authority. Cross-engine numerical disagreement does not by itself
prove a Colibri defect, byte identity is not imposed as an automatic native
requirement, and a different top token is not automatic proof of a defect.
Equally, an unexplained discrepancy is not dismissed merely because the
implementations differ. Proven arithmetic defects, invalid state transitions,
unexplained within-backend instability and unsafe execution remain
disqualifying. No numerical tolerance is invented or inferred from observed
gaps, historical disagreement or this small workload.

**Verdict vocabulary.** `accepted` = previously accepted evidence closes the
exact scoped row; `pending` = instrumentation and authority exist but required
target evidence has not been collected; `uncovered` = no reviewed procedure or
capture exists; `failed` = observed disqualifying result; `not applicable` =
only with a reviewer-recorded reason; `not a pass` = no promotion from a
diagnostic or different-context result.

## 1. Eight-row proposed acceptance matrix

| # | Obligation | Required acceptance criterion | Previously accepted evidence | Remaining evidence required | Disposition | Justification for change |
|---:|---|---|---|---|---|---|
| 1 | Mathematical correctness of relevant computation paths | Each named operation correct on recorded packed inputs via integer/high-precision oracle; integer `max_norm ≤ 1e-5`, f32 `≤ 0.01`, batch-one byte identity and sole 256×1 exception unchanged; each backend judged separately; no new kernel tolerance | Actual layer-0 IQ2 double oracle (nine rows, 4,608 lanes per matrix) and weighted-sum checks; `invalid=0` operation reports; compile-gated build provenance | Verifier binds oracle and final candidate source/objects/effective config; a separate oracle for any newly claimed SwiGLU/IQ3-down/reduction attribution | **accepted (scoped)** for tested operations; **pending** for final binding and new claims | None. Operation limits are unchanged; the oracle validates arithmetic only and cannot supply full-model logits, routing, state or token decisions |
| 2 | Reproducibility within each pinned backend | Two same-build/config/shape executions per arm and checkpoint with zero mismatches in the whole capture and committed tokens; whole-file SHA-256 equality of two distinct captures | Reference llama.cpp CPU: two replays byte-exact on all logits, IDs and weights (`D_ref = 0`); capture validator fixture PASS (18 records / 580 bytes); runner `--compare` controls | The 12 proposed v4 target launches: CPU and Metal × ends 8, 9, 37 × two repeats, each capture independently validated and compared under separate authorization | **accepted** for the reference; **pending** for Colibri target arms | None. Reference repeatability is not transferable to a different engine; a mismatch stays a failure of the advertised byte-reproducibility claim, never a tolerance |
| 3 | Integrity of KV, DeltaNet and other live model state | Complete logical live K/V (f16) rows and every DeltaNet rec/conv cell; exact shape/record count; within-arm byte identity across repeats; cross-engine values within pre-registered `B_state`; no allocated capacity, hash or sparse slice substituted | Model-free writer/validator fixture PASS and the documented 18-field shape contract; retained sampled state is explicitly not full state | Actual target captures with full logical state; an aligned cross-engine logical export; signed per-cell `D_ref_state`, `Q_state`, `B_state` | **uncovered / blocked** (fixture validates the writer only) | None. Keep within-arm byte identity; do not demand cross-arm byte identity. No live-state exporter is added here |
| 4 | Valid state continuation and reuse | Cold/reuse pair under a separately approved reuse procedure; exact committed order, positions and state generations; no rejected state reachable or duplicate publication | Within-backend position-34 rejection settled in each backend; normal Metal lookup/MTP refusal under the safety gate | Approved reuse procedure and matched logical reuse pairs; full-depth transaction controls; controlled Metal verify only under its own authorization | **uncovered / deferred** | None. A normal refusal does not qualify verification; explicit scope disposition is required if the obligation is revised |
| 5 | Actual CPU and Metal execution (dispatch, completion, publication, consumption) | CPU-only build availability and f16 KV; Metal: mapped registration → eligible command → commit → actual `Completed` → publication → first consumer, with per-phase submitted = completed = published = consumed; no pending/discarded/injected/failed dispatch; no flag-only arm or silent CPU fallback counted as Metal | Gated build provenance (Metal links qpack with dispatch prohibited; CPU links no qpack); runner process/phase evidence binding; 13/13 focused controls including live device-error stop; retained positive dispatch diagnostics | Effective execution evidence from the authorized v4 launches, including per-phase Metal accounting and CPU path confirmation | **pending** (tooling accepted, no target launch performed) | None. A requested flag, linked symbol or diagnostic check-only invocation is not dispatch evidence |
| 6 | Safe fallback, resource ownership, retirement and cleanup | Pre-submit refusal may recompute; after submission reconcile terminal state, publication and output or fail closed; owner lease drain; mapped lifetime; shutdown/refusal interleavings; terminate only the owned process group with no survivors; real device error is `untested / fail closed`, not `pass` | Simulated post-submit terminal, pre-submit fallback, dense refusal, owner fixtures, V2 controls, synthetic device-error SIGTERM stop with no survivors; approved process-owned CLI/serve lifetime matrix | Final-candidate source/object applicability binding; actual target cleanup and supervised restoration with before/after hashes; real-driver-error case stays explicitly unsupported/fail-closed | **accepted (scoped synthetic)**; **pending** candidate binding; **untested** real device error | None. Do not call an injected effective `Error` a real driver `Error` and do not provoke device loss |
| 7 | Accurate accounting and preservation of existing safety invariants | Legacy and v2 process-cumulative accounting reconcile per phase; 19-region phase/envelope/no-double-count ledger; admission and stop gates; campaign lock and fail-closed ledger; C30d/privacy/provenance | Lock-before-read, campaign identity binding, durable atomic verdicts, interruption refusal and later-arm refusal; 15/15 and 8/8 runner/campaign controls; non-launching v4 validation (84% minimum free, zero swap growth) | Actual target accounting values and emitted-value privacy; 19-region binding on the real candidate; source/identity binding of C30d r2 (42 offline, 57 runtime); supervised restoration | **accepted** for tooling and model-free controls; **pending / uncovered** for target actuals | None. Process-cumulative evidence is not a per-kernel or per-checkpoint dispatch trace |
| 8 | Independent cross-engine numerical observations | Retain full independent rows and routes as comparative evidence; report differences without assuming byte identity or same top token; no inferred tolerance; native correctness and safety obligations unchanged | Two byte-exact llama.cpp CPU replays with 800 routing records; end-8 investigation (§9 of the reference policy); end-9 full-row metrics and retained Colibri CPU/Metal rows | Named verifier disposition of the end-8 disagreement; decision on strict same-ID versus a signed bounded policy; aligned state export for any state claim | **evidence accepted; verdict blocked** | **Clarification only:** per the approved architectural position, byte identity and top-token parity are no longer automatic pass requirements, and disagreement is not automatic proof of defect. This changes verdict semantics, not native correctness or safety. All evidence, including disagreement, is retained |

## 2. Obligation-by-obligation ledger

### A. Correctness, reference and decisions

| Obligation | Criterion | Accepted evidence | Remaining | Disposition | Change justification |
|---|---|---|---|---|---|
| Selected-operation oracle | Real packed codes/scales, independent double/integer checks, unchanged thresholds | Retained actual-layer oracle and reports | Bind to final candidate; new oracle for any newly claimed operation | accepted (scoped) | none |
| Full-model numerical bound | `B_logit = max(2·D_ref, Q)` signed before measurement; `B_norm` and aggregate derived from it | `D_ref = 0` now measured, exactly; bound derivation itself is unsigned | Reviewer-signed full-graph `Q` and propagation report | blocked | none; `D_ref` does not replace `Q` or measure bias |
| Discrete decisions / rank margin | Exact IDs/order/positions/tokens; if bounded, sufficient only when margin `> 2·B_logit` | Reference rows and routes; historical top-choice data | Signed bound and verifier disposition; end-8 near tie | blocked; contrary strict-parity evidence exists | none; do not fit a tolerance to the end-8 gap or the 2/30 history |
| Live-state bound | Cell-wise `D_ref_state`, `Q_state`, `B_state` | none for model state | Aligned state export and signed bound | uncovered | none |
| Reference repeatability | Two pinned reference runs, full-row equality | Two clean monitored replays, byte-exact logits/IDs/weights | none for this row | accepted | configuration clarified as requested 64 / effective 256; documented upstream padding, no input/position change |
| Freeze prefix, checkpoints, capture shape | Hash-bound IDs, ends 8/9/37, 18-field shape | Frozen prefix SHA-256 `6441dd…99964d`; v4 shape/spec validation | Verifier signature on the frozen manifest | accepted (scoped) | none |
| Independent verifier and artifact binding | Named verifier binds source, objects, binaries, GGUF, tokenizer, environment | Binding manifests and retained hashes | Appointment and per-row applicability ledger | pending | none |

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
| Resource and campaign gates | Free/swap admission and stop thresholds; one model; fail-closed ledger | Fixture and target gates; non-launching v4 validation; device-error stop | Apply unchanged to authorized arms | accepted | none |
| Cleanup and restoration | Owned-group termination only, no survivors; supervised restore with before/after hashes | Monitored replays and controls with zero survivors | Target-arm cleanup and supervised restoration | accepted (replays) / pending (target) | none |
| C30d / privacy / provenance | 19-region ledger, actual emitted-value privacy, source/effective launch identity | r2 42 offline + 57 runtime checks; test-local privacy schema control | Independent binding on actual candidate | pending / uncovered | none; a test-local schema control is not production filtering |

### C. Coverage and scope

| Obligation | Criterion | Accepted evidence | Remaining | Disposition | Change justification |
|---|---|---|---|---|---|
| 12 v4 target launches | Ends 8/9/37 × CPU/Metal × two repeats under the shared ledger | Specs, index and non-launching validation pass | Separate authorization with `--target-authorized` | pending (zero authorized) | none |
| Parallel prefill `S ≥ 64` | Reviewed prefix and capture shape; gathered D3 positive evidence bound | none in the v4 matrix | Separate prefix/cell/capture | uncovered | none |
| Second independently selected prefix | Clear/near-margin prefix frozen by verifier, not chosen from a trial Metal run | none | Freeze and review | uncovered | none |
| Matched logical reuse | Cold/reuse pair under approved procedure | none (`COLI_PROMPT_CACHE=0`, `PPL=1` reset state) | Approve procedure and run pair | uncovered | none |
| Upper-context checkpoint | Pre-declared prefix/context and capture shape | none | Freeze cell or mark uncovered | uncovered | none |
| Controlled Metal verify / speculation | Separate non-bypassing safety-reviewed procedure; normal refusal intact | Normal lookup/MTP refusal; within-backend position-34 settlement | Separate authorization or explicit scope disposition | deferred | none; normal refusal is not verification |
| Dynamic backend alternation | Not required for CCTV placement | none | Explicit deferral record | not applicable (deferred) | none; do not reopen |
| Optional deferrals (layer-wide fusion, D5 GPU down, qpack/affine, other tiers, GLM, generic paths) | Per-operation exclusion with shared safety retained, or row kept and controlled | Linked-but-not-entered qpack; retained gathered D3 | Reviewer exclusion ledger | deferred / pending | none; an exclusion waives no shared safety row |
| E2 / C31 boundary | Only a qualified + architecturally approved E1 permits requesting E2 | Frozen CCTV placement accepted | Independent E1 sign-off | not applicable now | none |

## 3. Smallest defensible remaining qualification procedure

1. **Authority and binding (read-only).** Appoint the verifier; bind every
   fixture, runner, campaign, binary, GGUF and reference hash to the final
   candidate; issue a `pass|fail|inapplicable-with-reason|incomplete` record
   for each ledger row above. If no numerical policy or safety disposition is
   signed, stop here.
2. **Decide the numerical policy before any target measurement.** The measured
   `D_ref = 0` is now available; the full-graph `Q`/`Q_state`, `B_logit`,
   `B_norm`, `B_state` and the `margin > 2·B_logit` rule are still unsigned.
   Alternatively, a strict same-ID rule requires an explicit verifier
   disposition of the retained end-8 disagreement. Do not derive either from
   the observed gaps. Keep live-state rows blocked until an aligned logical
   export exists.
3. **Run only the existing 12 v4 launches**, one arm at a time, under separate
   authorization, using the unchanged supervised runner and target gate, after
   fresh storage and memory admission checks and with a unique evidence
   directory per arm. No rebuild, no new instrumentation, no force/verify hook.
   A failed arm or device error aborts the remaining campaign.
4. **Score offline.** Validate each capture, compare the two repeats within
   each arm by whole-file digest, derive execution evidence from the owned
   process log, and apply the pre-signed numerical policy to the reference and
   target rows independently. Report unresolved margins and every cross-engine
   difference without converting them into tolerances.
5. **Disposition the coverage gaps** (parallel prefill, second prefix, reuse,
   upper context, C30d obligations, controlled verify) as accepted under a
   separate authorization or explicitly uncovered. Do not silently waive them.
6. **Sign or stop.** Issue an attributed `qualified|failed|incomplete` E1
   decision. Only `qualified` plus architectural approval may request E2.

## 4. Exact remaining blockers and decisions

1. Verifier appointment and per-row candidate/artifact binding.
2. Signed numerical policy: `Q`, `Q_state`, `B_logit`, `B_norm`, `B_state`,
   aggregate rule and rank-margin rule, or an explicit strict same-ID decision
   with the end-8 disposition.
3. Aligned logical live K/V and DeltaNet state export and continuation
   semantics; without it, rows 3–4 stay blocked.
4. Profile/exclusion decisions for both pinned arms, preserving reachable
   shared safety.
5. Coverage dispositions for parallel prefill, second prefix, matched reuse,
   upper context and C30d/privacy obligations.
6. Separate target authorization for the 12-launch v4 campaign and supervised
   restoration with before/after hashes.
7. Controlled Metal verify and alternation remain deferred; normal speculation
   refusal stays in force.

**Disposition: reference experiment complete and byte-exact; acceptance matrix
proposed; no target authorization. E1 remains unqualified. Stop for
independent architectural review.**
