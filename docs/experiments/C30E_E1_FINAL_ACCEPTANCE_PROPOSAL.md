# C30e E1 — proposed final native acceptance matrix (for independent review)

**Status: policy accepted in principle; the v4 campaign stopped after its first
attempt, and the fresh v5 initial campaign is now complete.** E1 remains
**unqualified**. The v5 authorization is spent; no further Colibri target
launch, inference-service start, capability enhancement, E2 or C31 is
authorized here. The [master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) governs
safety and authority; the CCTV placement and preinstallation observer contract
remain frozen. The v5 campaign reused the same 12 workload cells as the
[v4 matrix](C30E_E1_TARGET_EXECUTION_PREPARATION.md#4-bounded-initial-ordinary-campaign-12-authorized-stopped-after-first-attempt)
with fresh specs, evidence paths and ledger, plus the retained diagnostic
binaries and corrected supervised runner. It does not waive any correctness
or safety obligation. See §5 for the current result and remaining procedure.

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

## 1. Eight-row proposed acceptance matrix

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

## 2. Obligation-by-obligation ledger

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
| Second independently selected prefix | Clear/near-margin prefix frozen by verifier, not chosen from a trial Metal run | none | Freeze and review | uncovered | none |
| Matched logical reuse | Cold/reuse pair under approved procedure | none (`COLI_PROMPT_CACHE=0`, `PPL=1` reset state) | Approve procedure and run pair | uncovered | none |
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

## 5. v5 initial campaign result and minimum E1 closure procedure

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

## 6. Offline native review and conditional E1 closure matrix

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

### 6.3 Finite conditional remaining-cell proposal

The smallest repeatable proposal combines the second prefix, `S=64` gathered
prefill, cold/reuse continuation and end-192 upper-context state into two
workload cells. **This is not a launch-ready or authorized matrix.** The
independent verifier must first select and freeze the second prefix; no such
token sequence or digest exists in the retained evidence. No trial Metal
run or reference replay may be used to select it.

Let `P2` be that verifier-frozen sequence of 193 token IDs, selected under the
existing independent clear/near-margin rule and not from trial Metal results.
Both cells use its first 64 IDs as the prompt, the accepted model/snapshot, pinned Python 3.14.8,
the retained diagnostic CPU/Metal binaries, argv shape `[binary, 16, 4,
prefix.json]`, f16 KV, `PPL=1`, and the unchanged v5 backend-specific profile
except where the reuse row explicitly lists cache settings.

| Cell | Exact proposed input and capture | Required assertions | Repeats and launches |
|---|---|---|---:|
| Parallel prefill / independent prefix | `prompt_ids=P2[0:64]`; `full_ids=P2[0:67]` (two scored positions after the prompt); capture `end=64`, `rows=64`, `logit_rows=1`, 40 layers, 10 attention layers, all 40 routed layers, f16 KV. Expected 7,744 records / 68,517,664 bytes. | Complete logical state and ordered routes for all 64 rows; raw final-row logits; Metal prefill phase has positive gathered D3 dispatch with submitted=completed=published=consumed and no fallback/error; CPU remains CPU-only; two captures per backend are byte-identical. | CPU ×2 + Metal ×2 = **4** |
| Cold/reuse continuation at upper context | `prompt_ids=P2[0:64]`; `full_ids=P2[0:193]` (192 input positions); capture `end=192`, `rows=1`, `logit_rows=1`, same model shape. Expected 7,824 records / 70,979,492 bytes. For each backend and each of two independent pairs, cold starts with a fresh empty private cache directory; warm uses the same directory and must restore exactly the 64-token prefix. Both use `COLI_PROMPT_CACHE=1`, `COLI_PROMPT_CACHE_MIN=64`, `COLI_PROMPT_CACHE_DIR=<pair-private-dir>` and `COLI_PCACHE_LOG=1`; all other effective settings remain unchanged. | Require explicit cache-save and exact 64/64 restore evidence; full logical K/V and DeltaNet state, logits, ordered routes and committed IDs must match cold-to-warm exactly within backend; each mode's two independent captures must also match byte-for-byte. Preserve/hash each cache artifact and prove cleanup. Cross-engine equality is not required. | CPU and Metal × (2 cold + 2 warm) = **8** |
| **Conditional total** | One sequential model/process at a time; no 192-row prefill. Capture storage is 841,906,592 bytes total, plus four actual cache snapshots, logs and at least 256 MiB free-storage reserve. | Fresh admission per launch: free memory ≥40%, absolute swap ≤2,600 MiB; stop below 20%, above 2,900 MiB absolute swap, on missing readings, >120 s, device/queue error, mismatch, failed restore or uncertain cleanup. The v5 minimum-free observation was 23%; it does not relax admission or stop thresholds. | **12 launches** |

Two blockers prevent authorizing these 12 launches now. First, `P2` is not
independently selected or hash-frozen, so exact IDs cannot responsibly be
predeclared here. Second, the current supervisor's exact allowlist fixes
`COLI_PROMPT_CACHE=0` and requires its existing prefill accounting; a full
cache hit skips prompt prefill. The proposed reuse arm therefore cannot pass
the current runner/profile contract. No runner/profile changes are made or
authorized. Independent review must either authorize a compatible pre-existing
supervised procedure or leave reuse uncovered; do not proceed by bypassing
the supervisor. Until both blockers are resolved, the remaining-cell
launch count is **zero authorized**.

### 6.4 Current obligation matrix

| Obligation | Status | Evidence or remaining closure |
|---|---|---|
| v5 ordinary CPU/Metal ends 8/9/37; six within-backend repeats | **accepted (scoped)** | 12 valid arms; complete validated captures and effective execution in the retained ledger |
| Structural logical K/V and DeltaNet capture | **accepted (scoped)** | Complete shapes, record order, finite values and full logical state; shared K/V prefix rows match across checkpoints |
| Selected-operation IQ2 arithmetic | **accepted (scoped)** | Existing independent oracle covers recorded layer-0 packed gate/up inputs and weighted sums only |
| Native mathematical correctness of complete logits/state | **uncovered** | Selected-operation oracle is limited to recorded layer-0 IQ2 frames; no complete state/graph oracle |
| Parallel prefill `S≥64` / positive gathered D3 | **uncovered** | Proposed four-launch cell; not run |
| Independently selected second prefix | **uncovered** | Independent verifier must supply the exact frozen `P2`; no trial Metal selection |
| Matched cold/reuse and upper-context end 192 | **uncovered** | Proposed eight-launch cell is incompatible with current fixed supervisor profile |
| C30d 19-region accounting | **accepted (r2 scope); pending candidate applicability** | Actual r2 ledger reconciles; source/binary identity differs from v5 target binaries |
| Production privacy / evidence handling | **failed / unqualified** | Synthetic schema control only; retained request and process artifacts are not privacy-minimized |
| C30d and v5 cleanup/restoration | **accepted (scoped)** | r2 stop/restore evidence and v5 owned-process cleanup both passed; privacy issue remains separate |
| Original v4 first-arm monitor failure | **failed (historical)** | Preserved unchanged; not a v5 arm and not repaired by later process absence |
| Cross-engine differences | **diagnostic only** | Retain observations under the accepted reference policy; no automatic native failure or equivalence claim |

E1 remains unqualified. Stop here for independent review and explicit
authorization of any future cell; success of the proposed 12 launches would
not itself qualify final E1.
