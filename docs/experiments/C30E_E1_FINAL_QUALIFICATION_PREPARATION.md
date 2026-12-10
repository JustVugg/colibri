# C30e E1 — historical final qualification preparation

**Superseded status/authority (2026-12-10):** retain this document as the
historical preparation and safety-contract record. V5 and the bounded
eight-arm P2 campaign are now complete and accepted in their stated scopes;
no repetition of P2 is authorized. The
[consolidated current ledger](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md) and
[finite remaining closure proposal](C30E_E1_REMAINING_CLOSURE_PROPOSAL_20261210.md)
govern the outstanding questions. Earlier descriptions below of missing
capture machinery, unlaunched P2 arms or required reference equivalence are
historical and must not be used as current execution instructions.
E1 remains unqualified; no implementation or execution authorized.

**Base:** `88a77b45e96b4447c24ea46f85fda04593ebb23e`.
**Status:** E1 **unqualified**; previous full-target authorization spent. This is
an evidence-reconciliation and *future* execution contract, not approval to
build or run anything. The [master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md)
governs safety and authorization; the
[frozen CCTV placement](C30E_PREINSTALLATION_OBSERVER_CONTRACT.md) is accepted
and not reopened here. Preserve frozen binaries, C30d r2, unrelated workspace
material and the normal Metal speculation safety gate.

**2026-12-09 separate authorization (recorded).** Independent review accepted
`8ae111e2` and the v6 D3 model-free qualification, and architecturally approved
the separated eight-arm matrix (four S=64 parallel-prefill, four cache-disabled
cold end-192) and the deterministic synthetic P2 selection. P2 binding is
complete without regeneration; the historical accepted snapshot digest is
preserved as the selection input. The isolated `-O3` CPU/Metal candidate is
built and the eight specs are statically validated, but no arm is launched and
E1 remains unqualified. Resource, execution, repeatability, cleanup, abort and
campaign gates are unchanged; the shared campaign enforces all four prefill
arms settling valid before any end-192 arm. Final review of the actual target
binaries is required before launch.

## 1. Evidence disposition — review before ordering a new experiment

“Reuse” means the stated observation may close **its exact tested row if an
independent verifier binds its sources, transitive dependencies and effective
configuration to the final candidate**; it is not an E1 pass. Historical row
labels such as `done` in the master §853 matrix are not blanket approval.
The precedence of later, narrower evidence over an older “missing” paragraph
does not erase other missing rows. The independent reviewer must issue a
`pass|fail|inapplicable-with-approved-reason|incomplete` record for **each**
applicable row 1–27, including 4a, and the target numerical/state rows.

| Requirement / master anchor | Retained evidence to reuse; precise result | Remaining action / non-claim |
|---|---|---|
| D1 and target owner lifetime (rows 2–3, 7–9, 27; §§1587–1685, 3966–4103, 4782–5009) | Independently accepted process-owned CLI/serve mapping contract; four reviewed owner fixtures, overlap/atomic registration, two-joiner retirement, unrelated registration progress, CPU fallback owner hold; same-link synthetic mapped slabs. Historical target registration: 78 bounded intervals, 5,399,347,200 bytes; positive dispatched/consumed gate/up. | Bind final source/object and mapping layout; actual CLI/serve effective launch, failure unwind, covered ranges and all applicable owners. Do not demand concurrent Qwen model destruction or claim forced exit is graceful drain. Raw slab registration is **not** `coli_metal_stats` tensor charge or residency. |
| Synchronous IQ2 **post-submit** and fallback (§§3987–4050, 4427–4475, 4567–4637) | `safety/iq2-terminal-20261204-v1/`: real encoded command committed, held by `MTLSharedEvent`, nonterminal observed, retiring leases stayed nonzero; actual completion callback observed **Completed** and released once; caller received *injected effective Error*. Dense, second GEMV and 65-row later-chunk CPU results were `1/2/130` selected dots, with earlier published GPU dots `0/1/128` discarded; standalone GEMM returned refusal with untouched sentinel. Later `iq2-terminal-outcome-20261204-v8/` typed result and v2 controls distinguished observed terminal, effective injected status, completion, unpublished `1/1/2` dots for the three engine cases, publication and consumer; pre-submit `...-v3/` and dense refusal `...-v2/` passed. v17 closeout repeated applicable boundary/consumer controls with 128/129/256 and rejected 257 slices. | **Do not rerun these as if the post-submit simulation were missing.** Verify final-candidate delta and old/new schema provenance, especially per-command slice conservation and actual first-consumer boundary. These controls do **not** observe an actual `MTLCommandBufferStatusError`, device loss or recovered queue, and do not establish full-model fallback state. Without a supported safe fault mechanism, give the real-driver-error case an explicit `untested; fail closed on observed error` disposition, never `pass`. |
| D2–D4, shape/format/refusal and positive paths (§§3747–3760, 4427–4477, 4782–4909) | Boundary, partial resolve, 64 supported and 65/128 refused API calls, 65-row caller chunk, copied/registered overlap, mixed format and no-IQ2 down; same-link S=1 two-command GEMV and S=2 one-command gathered multi through Qwen consumer. Target diagnostic prefill/decode and controlled verify emitted completed/consumed IQ2 rows; true target down remains CPU. | Final candidate format and slice/command/outcome mapping; target ordinary prefill/decode effective launch and publication/consumption; unexplored failures stay explicit. A helper return, request flag or profile manifest alone is not dispatch. Optional layer-wide fusion is **not** the demonstrated gathered D3 path. |
| Shared admission, counters, destruction and async terminals (rows 1, 4–6, 10–21, 23–26; §§3763–3774, 4083–4103, 4251–4316, 4427–4505, 4567–4668) | Reviewed shutdown/reinit, older GEMM, slot and admitted query controls at specified interleavings; V2 metadata mutex/generation snapshot (32-round paired values, old-generation close/reopen), attention/residency counter synchronization, selected async begin/end/abandon/finish-fault and spinner *sequential* cases. `tensor_bytes` raw pointer needs caller ownership **before** acquisition; async handle has exactly one terminal owner and an orphan can block shutdown. | Independently bind every **reachable** shared row, not just its status label. Approve a source-backed exclusion/owner protocol where appropriate or run the **one missing interleaving** after authorization; no generic demand to redo all fixtures. If a retained linked operation can still destroy a live owner or orphan a handle, E1 stays blocked; excluding its Qwen dispatch does not waive shared init/admission/drain. No concurrent Qwen free requirement is introduced. |
| Approved refusal (row 22) | Open/closed GPU KV write/clear refuse without host mutation/command. Qwen KV remains CPU. | Preserve refusal and logical KV/state obligations; E4 tests relevance, E4.5 repair only if separately authorized. No GPU KV performance gate for E1. |
| Operation mathematics (§§710–779, 3776–3833, 4105–4150, 4375–4426) | Independent actual layer-0 IQ2 packed-data double oracle on identical recorded codes/scales: sampled CPU and Metal each close to the reconstructed dot; operation-level integer `max_norm≤1e-5`, f32 `≤0.01`, batch-one byte identity and **sole** approved 256×1 exception remain unchanged. | Independent oracle for any **new claimed** SwiGLU/IQ3-down/reduction attribution; mathematical validity is not cross-backend bit identity or model-level acceptance. No new kernel tolerance. |
| Pinned reproducibility, model output/state (§§3747–3761, 3776–3833, 4375–4426, 4925–5002) | Authorized four-/two-arm diagnostics prove sampled phase dispatch and **negative** cross-backend evidence: 2/30 top choices differ; sampled routing, layer state and KV differ. One first-prefill row and hashes/sparse numeric samples are not full live state or full logits. | Pre-approve exact reference/quality policy; obtain independently verified same-profile repeatability and full matched logits, routes, live K/V and DN recurrence/conv plus continuation in the declared envelope. Do not pool CPU/Metal histories or substitute local oracle for state. A strict cross-backend decision parity claim already has contrary evidence. |
| Exact speculative transactions (§§3747–3761, 4375–4426, 4925–5002) | One controlled position-34 rejection settled *within each backend*; historical first surviving row and post-rejection state/token differences across paths. Normal Metal lookup/MTP drafting refuses under its safety gate. | Bounded full-depth state-transaction controls; separately authorized controlled Metal verify only with reviewed, non-bypassing procedure. Normal refusal does not qualify Metal verification. If the required path cannot be safely qualified, keep `blocked` pending **explicit** scope disposition. |
| C30d/privacy/provenance/resources (§§3747–3761, 3883–3920, 4782–5009) | C30d r2 42 offline + 15 runtime assertions (57 total gate checks); v17 replay of retained six r2 rows plus a **test-local** schema privacy control; bounded E1 resource and observer-cost fixtures, sampled target pressure, hashes and monitored cleanup. | On *actual candidate target* rows independently validate 19-region phase/envelope/no-double-count, actual emitted-value privacy, effective binary/model/env identity, bounded stability and cleanup. Private evidence storage and a self-asserted preflight do not establish those gates. E2 observer runtime overhead and clock qualification remain E3. |

**No redundant target replay.** The old first-prefill capture and historical
four-/two-arm sequences are immutable diagnostics. New target work must answer
their **specific missing** full-output/state/coverage questions, not repeat
their already-proven registration/first-dot fact. Where source or ABI changed
after a retained fixture, perform a read-only hash/call-path applicability
check first; only the affected bounded control may need replay.

## 2. Proposed observation-relevant capability and policy

Admit one native, hash-bound Qwen3.6 text-GGUF target profile: 40 layers,
256 experts/top-8, target IQ2_XXS gate/up layers 0–38, heterogeneous CPU
down and non-IQ2 layer 39/MTP. Retain D1 bounded aligned mapped-range
registration, status/lease/drain; D2 multi-row, 64-row bound/chunk;
D3 **gathered** multi-dispatch/complete host output; D4 per-matrix guards
and safe CPU fallback; ordinary S=1 GEMV and any reachable dense
`matmul_d`. Retain CPU attention, router, activation, down, residual,
f16 logical KV and DeltaNet state. Every linked/reachable shared device
init, queue, pipeline, admission, metadata, registration, owner, slot,
completion and shutdown obligation remains. This is a **scope proposal**,
not approval of exclusions.

Propose independently qualified **pinned** CPU and Metal-requested arms,
one effective execution family per session; no dynamic CPU↔GPU
interchangeability requirement for CCTV installation. Use the existing
profile's fresh non-inherited effective allowlist as a *proposal*, not as
proof of effective execution: CPU asks for no Metal IQ2; Metal requests
`COLI_METAL_IQ2_XXS=1`, `COLI_METAL_IQ2_ZC_REG=1`,
`Q36_GQ_ZC=1`, `COLI_METAL_IQ2_XXS_BATCH=1`,
`COLI_METAL_IQ2_FUSE_GU=0`; `Q36_EXP_I8=0`, CPU `Q36_KV=f16`,
no qpack container, alternate tier, cache-route override or diagnostic
force. Ordinary arms disable lookup/MTP; normal speculation refusal is
retained, not overridden. Pinning never turns an attempted GPU operation
or a silent CPU fallback into a positive Metal arm. A pre-submit refusal
may safely CPU-recompute; after submission, reconcile observed command
terminal, publication and selected output, and either preserve an approved
checkpoint/recompute **under a defined owner and state contract** or fail
closed. Do not assume CPU and Metal results are interchangeable.

Independent criteria have four **separate** verdicts:

1. **Mathematical:** compare both backends independently to reconstructed
   packed-input IQ2 integer/high-precision references; retain existing
   operation thresholds and the single approved exception. Prove the stated
   propagation arithmetic separately if it is used to attribute model
   divergence.
2. **Pinned repeatability:** two same-backend, same-build/configuration/shape
   executions for every path advertised as byte reproducible; full logits,
   ordered routes, applicable state and committed tokens must have **zero
   byte mismatches** for that advertised claim. A failure does not authorize
   a silent approximate policy.
3. **Model acceptability:** full finite logits, token/route decisions, live
   K/V and DN recurrence/conv at matched semantic checkpoints, cold/reuse
   and continuation, against an **approved reference and pre-registered
   pass policy**. Exact decisions/byte state where required; no model-level
   tolerance currently exists. Cross-backend comparison remains a recorded
   E1 obligation even though alternation is deferred. If strict parity is
   mandatory, the existing 2/30 discrepancy prevents a pass unless resolved;
   pinning alone cannot resolve it. If a bounded policy is considered,
   justify and approve its reference, budget, margins, state/continuation
   and discrete-decision rules **before** new measurements.
4. **Transaction integrity:** committed rows/tokens, positions, state
   generations, RNG/metadata and accepted order exact; no rejected state
   reachable, duplicate publication or stale owner. Snapshot restoration
   byte-exact where claimed; compare retained forward values and settled
   state under the separately approved model policy. CPU ordinary
   qualification does not stand in for controlled Metal verify.

| Deferral proposed for approval | Required disposition / retained evidence |
|---|---|
| Layer-wide gate/up fusion | Defer optional `FUSE_GU`; keep gathered D3. **Explicit D3 interpretation or scope revision** if original D3 required layer-wide fusion. Record negative path and positive gathered multi. |
| D5 IQ3 GPU down; standalone GPU KV | D5 never authorized; down CPU. KV write/clear approved refusal, CPU state authoritative. No new E1 scope revision, but record applicability and E4 relevance deferral. |
| qpack/affine (linked), other tiers/adapters, GLM fused and generic sync/async MoE, clamped paths, training | Approve **per-operation effective-profile exclusion** or retain the row and its missing controlled interleaving. Negative source/link/effective-path control cannot waive shared init, stats, owner, admission or drain. Segment/Edge hypothetical Metal variants not qualified by target Qwen. |
| Spinner, residency-set, untracked hazard variants | Approve effective off-profile exclusion and verify init flag/absence; retained shared init/shutdown and counter contracts persist. |
| Dynamic alternation and normal Metal speculation | Explicitly defer alternation for CCTV, without claiming cross-backend equivalence. Preserve normal speculation refusal; controlled Metal verification is a separate safety-reviewed authorization and unresolved E1 obligation unless its scope is **expressly** revised. |

## 3. Smallest **conditional** executable matrix and finite order

There is **no existing single qualification runner** that authenticates the
final target CLI/serve profile, emits full live KV/DeltaNet state/full logits,
proves all effective exclusions, enforces a pre-approved model policy and
preserves a non-bypassing Metal verify gate. The existing
`c30e_e1_compare.py` is explicitly **diagnostic**: it inherits ambient
environment, fixes OMP to 1, uses bounded/sampled numeric trace at layers
0/1/3, and its verify arms use `C30E_VERIFY_AT`. Its `--execute` flag is
not authorization. The check-only profile gate checks a supplied manifest,
not actual execution. Therefore the runnable commands below either cover
**bounded existing controls** or are **diagnostic components only**. The
final full-target and controlled-verify cells are executable *only after*
the named authority supplies and reviews a qualified capture/procedure
meeting the stated contracts. Do not substitute a diagnostic command for
that missing facility or enable a force hook on the normal observation
binary.

Command placeholders (`<...>`) must be resolved to fresh, independently
hash-bound private paths **outside the checkout**; these are proposals,
**do not execute on this authorization**. Run one matrix cell at a time.
For all synthetic monitored fixture cells: admission free≥40%, swap≤3400
MiB, no stale experiment process; stop free<20%, **swap growth**>256 MiB,
loss of safety readings or 30 s; capture exit/result/log/memory hashes,
terminate **only** the owned process group, verify no survivor. Full-target
cells have the distinct admission free≥40%, **absolute** swap≤2600 MiB,
no stale process, at most one large model; stop free<20%, absolute
swap>2900 MiB, >120 s or missing readings; abort **remaining arms**
on correctness mismatch, GPU Error/queue loss, instability, incomplete
coverage or restoration uncertainty. Record partial evidence as incomplete,
never pass; do not disturb the production service without an approved
restore procedure and independent before/after hashes.

| Order / question and unresolved row | Existing evidence / why insufficient | Future command, workload, configuration | Objective observation and disposition |
|---|---|---|---|
| **0. Authority, applicability and profile decision** (all applicable rows) | Historical accepted fixtures and v12/v17 manifests are scoped to recorded blobs/links; typed result, owner and full candidate have changed. | **Read-only reviewer work:** hash `git show` final source/dependencies and private artifact hashes; independently compare `source.patch`, objects, command lines, linked symbols, target GGUF/format and effective flags to the final candidate. `python3 c/tools/c30e_e1_observation_profile.py --check-only --spec <reviewed-spec.json>` is a **non-executing input check**, not proof of runtime or verifier identity. Approve each profile exclusion and model/reference policy first. | Row ledger records exact binding and `pass/fail/inapplicable/incomplete`. Reject self-asserted `passed`, wrong binary, unexpected link/flag or mismatched checksum; no target launch. **If no approved numerical policy or safety disposition, stop here.** |
| **1. Only uncovered machinery controls** (shared rows, if row 0 finds a changed/unbound case) | Post-submit simulated effective error, pre-submit fallback, owner drain, V2 slice units and metadata snapshot already have bounded monitored PASS; a real GPU `Error` was **not** produced. | **Conditional, not automatic:** `python3 c/tools/c30e_e1_terminal_fixture.py --fixture terminal --out <fresh-private-terminal-dir>`; select `--fixture pre-submit`, `dense-refusal` or `profile` with its **own fresh directory only if that row/source changed**. The runner itself compiles and executes; neither action is allowed now. Use current exact linked source, stock backend, 1 OMP worker, no model, monitored 30 s. | Retain actual `Completed` vs injected effective `Error`; terminal/owner release once, no early free, correct unpublished/discarded and CPU 1/2/130-dot final bins, positive S=1 and S=2 consume, no forbidden dispatch, no false outcome. A true device `Error` remains `untested` absent a supported non-destructive facility; no need to provoke device loss. Revalidate other shared rows only for specifically identified uncovered interleavings or approve a negative scope control. |
| **2. Final-target ordinary pinned CPU/Metal** (effective D1–D4, output/state, C30d/privacy) | Target phase diagnostics prove some positive work, not pinned repeated full state, upper-context, exact launch or privacy; v17 schema test is not production filtering. | **Requires separate authorization**. P2 shall be frozen by an independent verifier using the exact candidate snapshot/tokenizer, deterministic corpus-derived selection and a signed digest; no model-output margin label is inferred. The bounded launch matrix is four S=64 parallel-prefill arms (CPU/Metal ×2) plus four cache-disabled cold end-192 arms (CPU/Metal ×2). Each capture requires full logits/ordered routes/full live K/V and DN rec/conv. Cache reuse is a separate reviewed supervisor/profile adaptation, not part of this matrix. Reuse C30d workload only as a separately controlled slice. | Both arms independently meet mathematical limits and announced reproducibility; Metal positive registration→eligible command→commit→actual Completed→publication→first consumer, with typed refusals and no prohibited path. Full matched state/output and decision results meet **pre-approved** policy; strict parity is not presumed. Validate C30d 19-region target ledger, actual privacy values, resource monitoring, cleanup and source/effective identity. If approved policy cannot accept observed differences, **fail E1** rather than infer a new tolerance. The diagnostic check-only/execute alone cannot supply these observations. |
| **3. Exact transaction and controlled verify** (only if still applicable and separately authorized) | Existing position-34 within-backend settlement and normal gate refusal do not cover all depth/state or qualify Metal verify; historical force hook is not an authorized bypass. | **First** independently approved bounded transaction harness for `Q36_SPEC_ROWS=8`: 35 `(drafts,accepted)` pairs over drafts 1–7, plus no-draft and reject→accept→ordinary continuation, CPU and any safely applicable Metal path, no model for the state-table enumeration. **Then**, only under a separately approved non-bypassing controlled verify procedure with the normal production gate intact, the smallest pre-registered target clear/near, cold/reuse and context cells needed to confirm real verify GPU completion/consumption and retained/rolled-back state. No existing `c30e_e1_compare.py --arms *verify* --execute` command qualifies this obligation: it sets diagnostic `C30E_VERIFY_AT`; do not use it as authorization or a way around the safety gate. | Exact transaction metadata and snapshot restoration, pre-rollback surviving row, settled state and first subsequent ordinary step under the approved reference; positive per-phase Metal command proof where claimed. If safe verify cannot be provided, record `blocked` and request explicit scope disposition, **not** `pass` from normal refusal. |
| **4. Independent sign-off and restoration** | Review of artifacts is not approval; a stopped run is not a qualified arm. | Reviewer verifies hashes, independent oracle/coverage report, per-row decisions, resource/abort logs and before/after engine/observer/config hashes; archive in established private evidence root. No E2 command. | Signed/attributed E1 decision `qualified|failed|incomplete`, with explicit actual-device-error limitation and every deferred path. Restore original service/binary/config/observer through the separately approved supervised procedure if temporarily changed; compare identities and ensure no experimental child. **Only qualified + architectural approval** permits requesting E2 separately. |

**Finite stopping rule:** after row 0, run **only** an uncovered safety
cell; after safety/policy approval run the pre-registered ordinary cells once
per required repetition/context; run controlled verify only under its separate
authorization. A failed safety or numerical/state gate stops remaining
arms. An unavailable capture or policy produces `incomplete`/`blocked`
and a reviewer decision, **not** another exploratory target run.

For the separate C30d workload *slice*, its existing client invocation is
`python3 researchLogs/logs/colibri-c12-workloads/c30d_workload.py --phase on --out-dir <fresh-private-dir> --api-key <approved-secret> --base-url <approved-isolated-endpoint>`
against a **separately authorized, supervised side service**; the script
cannot establish effective engine identity or model state on its own.
`--phase off` is the corresponding workload label, not an observer-off
qualification claim. Use `c30d_preflight.py --jsonl <captured-timings.jsonl>`
for the existing aggregate gate, followed by independent target phase,
full-state, privacy and source/effective-launch review. A token/trace
comparison command such as
`python3 c/tools/c30e_e1_state_compare.py --cpu <cpu.numeric> --other <metal.numeric> --expect-coverage <reviewed-coverage.json> --out <report.json>`
qualifies **only the covered numeric sample**; `--tolerance 0` means exact
samples, not complete state. No key, model path or trace payload belongs in
a public manifest.

## 4. Installation prerequisites versus CCTV research

**Before E2:** the applicable D1–D4 and reachable shared safety rows, honest
typed outcomes/owner and fail-closed behavior, pinned ordinary target
correctness and full model/state/reference decision, applicable separately
authorized verify or **explicit scope change**, C30d/privacy/provenance,
resource-bound cleanup, and independent E1 approval. An untested real
device fault requires an explicit fail-closed/unsupported disposition;
do not fabricate a hardware fault fixture or call a simulation a driver
error. The original post-submit/ownership/V2 synthetic controls can be
accepted without rerunning when identity applicability is verified.

**After E2/E3:** CCTV resolves readiness, CPU scheduled/runnable and
barrier gaps where measurable, command-host clock correlation, resource
contention proxies, KV relevance, critical paths and conservative
recoverability; E4/E5 require separate authorization. No GPU-core occupancy
promise, dynamic heterogeneous placement, C31 optimization, GPU KV repair
or demonstrated throughput improvement is required to *install* a qualified
observer. E2 implementation and E3 runtime qualification remain distinct
gates under the accepted frozen placement contract.

## 5. Explicit architectural decisions; stop

1. Appoint independent verifier/authority and approve source/artifact binding
   and row-by-row applicability; settle remaining async terminal owner,
   raw-pointer/free and shared-init/admission safety rows without silently
   treating historical `done` as complete.
2. Approve/revise each optional deferral in §2: especially D3 layer-wide
   interpretation, linked qpack/affine, generic async/clamped and GLM paths,
   variants, and dynamic alternation. No shared safety waiver follows from
   excluding a dispatch.
3. Approve **before a target run** the pinned-profile reference, exact
   required model decisions/state, or a separately justified pre-registered
   nonzero model policy; the present operation-level limits are not a
   model-level budget. Adjudicate the known strict cross-backend negative
   evidence. Choose prefix/context/coverage cells and independent
   validation authority.
4. Decide whether controlled Metal verify remains mandatory and provide a
   separately approved safe, non-bypassing procedure or explicitly revise
   scope. Normal Metal speculation refusal remains in force either way.
5. Authorize any later bounded rerun, full-target capture and supervised
   service restoration **separately**; approve a qualification-ready
   full-output/state capture and effective-launch procedure, which does
   not yet exist in the diagnostic comparison runner. Specify the
   real-driver-error limitation as unsupported/fail-closed or require a
   supported safe test; never claim it passed from injected status.

**Disposition: E1 unqualified; no experiment authorized here, no E2, C31
or Hy4. Stop for independent architectural review.**
