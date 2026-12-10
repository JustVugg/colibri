# E1 offline native correctness and applicability review — 2026-12-10

**P2 execution closed; no further repetition of its eight arms. E1 unqualified.**
This is a source/artifact review, not independent final E1 sign-off.
No engine, fixture executable, reference engine, service, compiler or
preprocessor was run. Existing Python readers validated retained data.
No credential, retained request text, completion or raw input IDs are copied
into this review or its new audit artifact.

## 1. Evidence register and candidate boundary

Private evidence paths below are relative to
`/Users/creemac/colibri/c30e-e1-evidence/`, except D1.
The [audit binding](C30E_E1_OFFLINE_CLOSURE_20261210.json) pins exact reports.

| ID | Exact evidence | Accepted scope and candidate |
|---|---|---|
| C1 | `gated-diagnostic-binding-20261208-v2/result.json`; V5 specs/manifests | Original gated candidate: CPU `301fa35e…`, Metal `c35d9ec0…`; `qwen36.c` digest `9f1bc003…`. V5 evidence remains attached to this version |
| C2 | `target-candidate-20261209-d3-v1/candidate-binding-20261209.json`; its `result.json`, dependency files and linked object digests | Accepted gathered-D3 diagnostic candidate at `8ae111e2`: CPU `301fa35e0de9da2197577ee12d1dec634bd68f9f44df3468af40589ee4c87281`; Metal `329e2275ad5cccc3e16e9369757007de33bb6d2582ee44b4efc3fd2caae6e643`; `qwen36.c` `130773aaaa82a1293767efa0a986c165f3c10db3fda82d6f023a9dfa88491e95` |
| V5 | `target-matrix-20261208-v5/campaign-reconciliation.json`, `campaign/campaign.json`, per-arm manifests/captures/execution JSON | 12 valid ordinary arms; CPU/Metal × ends 8/9/37 ×2; six exact pairs on C1. No claim that C1's Metal binary is C2 |
| P2 | `target-matrix-20261209-synthetic-p2-v1/cleanhost-20261210-v1/{cpu-reuse-revalidation,recovery-binding,campaign-results,offline-final-audit}.json`; eight-entry ledger | Four prefill64 and four cold end192 entries on C2; two CPU imports explicitly revalidated, six new arms; four exact pairs and four shared-prefix KV comparisons. Accepted by review of `e53ba686`; now closed |
| S1 | `C30E_E1_RECOVERY_20261209.{md,json}`, `C30E_E1_CLEANHOST_20261210.{md,json}`; P2 launch/source bindings and each `memory.jsonl` | Corrected native sysctl/dispatch union, live availability, event-timed/latching gates, frozen policy, verified process and observer cleanup. Accepted for exercised controls and campaigns, not a retrospective requalification of older failures |
| O1 | `probe-20261204/comparison/first-prefill-authorized-20261204-v1/analysis/prefill-review.json`, preserved `.prefill-op` files and GGUF binding | Nine recorded layer-0 gate/up rows, 4,608 output lanes **per matrix per backend**, identical recorded packed inputs; double oracle and separate weighted-sum/residual checks |
| F1 | `safety/iq2-profile-d3-diagnostic-20261209-v6/{result.json,fixture.log,source.patch}` | Accepted model-free same-link S=1/S=2 dispatch, gathered publication/consumption, partial-refusal accounting, slice ownership/capacity, CPU KV roundtrip and GPU KV refusal. Every recorded repository C dependency matches C2/current source |
| F2 | `safety/iq2-profile-policy-control-20261209-v9/{result.json,fixture.log,source.patch}` | Same final inference-source/ABI coverage as F1, retained valid result; this review hashes/reuses it, not reruns it |
| F3–F5 | `safety/iq2-profile-closeout-{terminal,pre-submit,dense-refusal}-20261204-v1/` | Typed terminal/fallback and metadata controls. Backend, headers and result ABI match C2 exactly; **Qwen caller source differs**. See §4; no blanket transfer |
| X1 | `numeric-fixtures/numeric-controls-final/result.json`; `safety/qual-capture-fixture-20261208-v1/`; `c/tests/{c30e_e1_numeric_state_fixture.c,test_c30e_e1_qual_capture.c}` | Seeded state export, finite/capped traces, complete writer/validator structure and malformed-input refusal. Numeric trace body unchanged at C2; not a DeltaNet mathematical fixture |
| L0 | Checkout `c/.c30e-build/{query-close,kv-refusal,async2,async2.out,iq2_l3_test.out,iq2_l4_test.out,iq2_lifecycle_test.out,iq2_lifetime2_test.out,iq2_oldgemm_test.out}`; `c/tests/test_iq2_xxs_metal.c`; master public-operation matrix and recorded follow-ups | Exact retained historical interleavings, inventoried by hash in A1's `shared-control-inventory.json`. Missing old source/object-to-C2 delta binding is **pending**, not a new PASS |
| D1 | Checkout `researchLogs/logs/c30d-runtime-r2-20261202/`; `C30D_BASELINE_AND_QUALIFICATION.md`; `c30d_preflight.py`, `c30d_compare.py` | Historical C30d r2: 42 offline +15 runtime assertions; six requests, original 19-region ledger and successful side-engine stop/restoration. Different executable, OMP configuration and effective paths |
| A1 | `offline-closure-review-20261210-v1/{review,fallback-source-binding,supplemental-bindings}.json` | This read-only audit: all 20 accepted captures/ten repeat pairs; oracle re-evaluation and original build/source/binary provenance; candidate/fixture/source delta binding; 35 non-build C30d predicates, 15 **retained r2** runtime assertions and six-row envelope reconciliation |

C2's accepted `qwen36.c`, backend, accounting/capture headers, qpack objects
and all three recorded executable hashes still match their build binding.
The CPU executable is byte-identical across C1/C2. Metal's binary changed,
so V5's Metal observations are retained as C1 evidence, not relabeled C2
runs. C2 has its own accepted positive P2 execution evidence.

## 2. Maximum defensible native correctness claims

### 2.1 Arithmetic: operation evidence, not a graph oracle

The existing read-only oracle was applied again to the **same retained**
CPU/Metal dumps and selected GGUF bytes. Its complete returned oracle result
matches O1 exactly. No model was instantiated and no new reference was built.

| O1 aggregate observation | CPU | Metal |
|---|---:|---:|
| Gate maximum absolute difference from reconstructed dot | `1.2375579760970368e-6` | `4.6033362988140425e-7` |
| Up maximum absolute difference | `3.0917487903181495e-7` | `1.9661889716360292e-7` |
| Recorded oracle diagnostic outliers, gate/up | 0 / 0 | 0 / 0 |
| Rounded residual-add mismatches, 2,048 lanes | 0 | 0 |

These numbers are **observations**, not new tolerances or a propagated
model error budget. The accepted operation gates remain those in
`c/tests/test_iq2_xxs_metal.c`: integer `max_norm≤1e-5`, f32 `≤0.01`,
batch-one identity, and only its already approved deterministic 256×1
exception. O1's diagnostic rounding-envelope/outlier calculation is not
promoted into a new acceptance criterion.

Applicability is stronger than matching labels: `ggml_quants.h` and the
canonical grid/sign tables match the oracle-era source byte-for-byte.
Both `mm_iq2_xxs_gemv` and `mm_iq2_xxs_gemm` bodies match exactly between
the oracle-era revision and C2. F1/F2 bind the current gathering, input,
output and first-consumer paths; P2 supplies effective C2 execution.
Thus the named arithmetic evidence applies to those tested C2 operations.

Limits: canonical tables are shared, not independently proven; selected
operation inputs do not cover every expert/layer/shape. The weighted-sum
check conditions on recorded down outputs; it does **not** independently
validate down projection, SwiGLU, attention, normalization, routing,
lm_head or all DeltaNet transitions. `invalid=0` accounting proves no such
mathematical property. No full-graph correctness, rank margin, token quality,
CPU↔Metal equality or independent full-state reference is claimed.

### 2.2 Structural completeness and repeatability

A1 independently revalidated all 12 V5 and eight accepted P2 captures against
their actual specs and terminal ledger/manifest hashes. All ten repeat pairs
match exactly. The exported input-ID records match the frozen input positions;
only match booleans, not IDs, were emitted into the new audit.

The writer `c30e_qual_state` reads all live K/V rows via `q36_kv_at` and all
DeltaNet rec/conv cells, after prefix-record and `kv_len` advancement.
The validator checks exact size/order/headers, shape, finite values, routed
expert uniqueness/range and final DONE. C2's raw writer is gated and creates
a fresh owner-only file; normal builds do not thereby become production
payload loggers.

**Coverage precision:** `logit_rows=1` is a full vocabulary row at the named
checkpoint, not all logits at all prompt positions. A prefill64 capture
contains 64 route/ID rows per applicable layer; an end192 capture contains
the last forward's single route/ID row, not a trace of all 192 transitions.
Likewise teacher-forced input-ID correctness is not proof of free-generation
token quality. The two checkpoints are full state snapshots, not full
intermediate arithmetic input histories.

X1's unchanged numeric trace function exports known seeded data correctly.
The fixture assigns rec/conv arrays; it never computes a DeltaNet forward.
It cannot be cited as a recurrence or complete-state mathematical oracle.

### 2.3 Continuation: what the retained state actually establishes

A1 independently streams all accepted capture records. For each pinned
backend, V5 K/V positions `[0,8)` remain exact at ends 8/9/37; P2 positions
`[0,64)` remain exact at ends 64/192, including all ten attention layers,
both heads and both K/V payloads. P2's four accepted comparisons each cover
2,560 logical K/V records. This is strong evidence of append-only
shared-prefix addressing and bounded cold-continuation consistency.

Source `step_ex_control` updates the prefix record and logical end after
the layer chain; `c30e_qual_state` samples that boundary. `q36_kv_at` maps
`(head,position)` through the allocated stride; `ensure_kv` preserves head
strides and copies live rows on growth. These are source-backed mechanisms,
not proof that the attention-produced numbers are mathematically correct.

For DeltaNet, the source implements, per head and in row order:
decay `S_d = exp(g) S`, prediction `kᵀ S_d`,
delta `β(v − kᵀ S_d)`, update `S' = S_d + k deltaᵀ`, output `qᵀ S'`,
with convolution-ring advance and gated normalization. This expresses the
intended invariant and required ordering; retained snapshots omit all
per-step projected q/k/v, gates and prior states needed to check it across
the full model. No offline reconstruction of those missing operands is
invented. R1 proposes a bounded same-source transition fixture, not a new
full-model engine.

All accepted ordinary arms disable prompt-cache restoration and speculation.
Therefore they establish neither `q36_pcache_restore` behavior nor complete
speculative rollback/accept transactions. Historical position-34 tests close
only their actual within-backend settlement case.

## 3. C30d applicability and privacy

### 3.1 What transfers, and what does not

The r2 source resolves exactly to `8ac2b3c5:qwen36.c`, digest
`d16224b3…`, and its quant header `0359b338…`; C2 differs. All twelve
`q36_exec_*` accounting helper bodies inspected are unchanged, including
reset, begin, worker/add/end, region selector and emitter.
All **35 source/configuration-only predicates** before the build section
of `c30d_preflight.offline()` pass on current source. A1 deliberately did
not run the remaining seven compiler/preprocessor/build checks.
The 15 runtime assertions pass when replayed over the retained r2 rows.
This is **35 current read-only predicates +15 historical assertions**,
not a fresh candidate 57/57 pass.

| Assertion group | Directly applicable evidence | Candidate gap / exact disposition |
|---|---|---|
| Include-order, hook declarations, enum/name order, CPU hook locations | All corresponding source predicates pass; helper bodies unchanged | Source applicability accepted; no fresh compiler/preprocessor claim |
| Fixed 40 layers /30 DN /10 attention /256 experts/top8/intermediate512 | Bound C2 snapshot and source predicates | Applicable fixed-model invariants; not new performance evidence |
| Single-owner prefill/decode envelopes; S=1 fallback; phase selectors | Current source predicates pass; r2 history reconciles | Must observe current ordinary candidate counters under its real execution path |
| Serial SGEMM ledger (`team=1`, workers/body zero, capacity=wall) | Source rule remains; historical r2 asserts it | Candidate runtime values absent from V5/P2 |
| Multi-worker CPU body/capacity/key consistency | r2 OMP=6 pass | Pinned E1 OMP=1 cannot demonstrate multi-worker assertions. Requires explicit scoped non-applicability, not fabricated workers or reduced old gate |
| Prefill/decode/verify in one request | r2 covered all three | Current ordinary profile disables verify; positive verify is not an ordinary E1 launch. Obtain explicit scope disposition, not a bypass or PASS from missing data |
| CPU inner-call multiplicities and 4× MoE/attention relation | Correct for retained CPU r2 code path | Metal IQ2 bypasses some generic CPU hooks. The old `2× hold` inner count is not a universal GPU invariant; positively classify CPU/GPU ownership and map units before validating current ledgers |
| Thirty DN layers per applicable decode/verify row; parent/subset/no-double-count | Existing equations and r2 report remain useful | Need actual candidate ON records with phase-aligned envelopes, router/shared subsets, nonnegative residual and unchanged applicable tolerances |
| Profile ON/OFF output identity / safety | Historical six-request r2 result | No C2 ON/OFF claim. V5/P2 exact allowlists do **not** set `Q36_EXEC_PROFILE=1`; their IQ2 process counters are not the C30d ledger |
| Effective process/model/environment and cleanup/restoration | r2 history accepted separately; C2/P2 have independent launch and cleanup bindings | Do not transfer r2 executable identity or service restoration into a new service claim; proposed CLI-only closure needs no service disruption/restoration |

Keep the original runtime gate intact for its advertised r2 scope. A new
explicit ordinary-profile applicability checker is necessary if that narrower
E1 scope is approved; it must not call absent verify/multi-worker data a full
57-check pass. No core-occupancy, clock-correlation or E2/E3 overhead promise
is required to establish correct existing accounting.

### 3.2 Minimum production privacy corrections

Production privacy remains **failed/unqualified**, separately from numerical
and accounting correctness. A1 inspected only top-level field presence in
the six retained ON request artifacts: all six retain payload-bearing fields.
No field values were serialized. The previous credential-bearing process
evidence remains restricted and unchanged; no credential was read out or
copied here. Its owner should rotate any still-valid exposed credential.

The actual server timing sink (`c/openai_server.py`, `with_timings`) already
persists mostly numeric telemetry; it is **not** equivalent to the workload
archive. However it accepts arbitrary numeric `exec_*` names and free strings
for reuse source/miss. The test-local `privacy_filter` in
`c/tests/c30e_c30d_e1_closeout_test.py` does not protect this production sink,
the C30d request writer, HTTP-error diagnostics or process-evidence capture.

Smallest correction boundary, proposed only:

1. At actual observability/evidence **egress**, exact key/type/finite-number
   allowlists; fixed phase/reason enums; generated opaque IDs independent of
   user data; exact region×metric names, not arbitrary `exec_*`. No payload,
   token IDs/strings, tool content, secret, arbitrary path or caller-supplied
   identifier in normal telemetry. Do not redact legitimate API responses.
2. Qualification clients must compare content **in memory**, emit only
   authorized booleans/counts and artifact identities, and never persist
   request/reply/content/reasoning or print HTTP response bodies. An unsalted
   text hash is not a general privacy substitute.
3. Credentials through a reviewed non-argv secret channel (for example an
   inherited descriptor); no command-line/environment dumps. Process proof
   uses owned PID/start identity and executable digest, not raw command lines.
   Do not modify the convenience launcher to accomplish this.
4. Unknown field, bad type, nonfinite number or unsanitizable error is
   rejected/dropped with a fixed non-sensitive status. Private raw gated
   numerical qualification captures remain a separately approved exception,
   never silently enabled as production telemetry.
5. Qualify the **actual writer/error/process paths**, not just a schema helper:
   synthetic unique canaries in nested payloads, IDs, paths, auth/header and
   error fields; positive required telemetry preserved; zero canary bytes at
   every persisted/stdout/stderr sink; no HTTP service or real credential is
   needed for this model-free path test. R3 specifies finite qualification.

## 4. Ownership/fallback and public-operation dispositions

F1/F2 match all their recorded repository C dependencies exactly, including
C2 Qwen/backend/result/accounting/capture headers. Reuse those controls;
do not rerun the accepted D3/profile cases.
For F3–F5, A1 reconstructed their dirty-source versions from recorded Git
base plus `source.patch` and matched the exact retained Qwen digests.
Single-GEMV wrappers remain identical, but paired/multi/batched wrappers
and `moe_gq_run` are not byte-identical (slice/accounting and D3 changes).
The backend terminal/lease/result ABI and metadata controls remain applicable;
changed caller accounting needs the one targeted R1 terminal refresh before
claiming the old caller PASS applies wholesale.

The original public-operation matrix is a checklist, not an automatic
whole-backend certificate. The following is the current **proposed
applicability disposition**, retaining the original criteria and limitations.
`Scope decision` below requires independent approval; it is not “tested”.

| Master row(s) | Required property / effective applicability | Evidence and remaining gap |
|---|---|---|
| 1 init/shutdown/available | Shared admission close/drain and ordinary process lifetime | F1/F2 and successful P2 teardown support exercised scope; historical race cases need their exact artifact binding, not another target campaign |
| 2 register batch | Atomic complete publish, overlap refusal, no partial mapping exposure | Accepted owner/mapping contract; F1/F2 overlap/lease checks and C2 target registration; preserve original partial-registration fixture result |
| 3 unregister | Tombstone and all joiners drain before unmap | Same backend lifetime implementation and retained owner controls; no graceful-drain claim from SIGTERM histories |
| 4 queries | Device reads only while admitted; refuse after close | Shared obligation; retained admitted-query interleaving only, no blanket all-races claim |
| 4a stats | Coherent tensor/slot pairs and generation-safe publication | F3 `check_metadata`, exact current backend and unchanged test; F1/F2 raw slabs report zero tensor charge. Not occupancy or residency |
| 5 tensor_free/bytes | Admitted lifetime; caller owns raw pointer before bytes acquisition | Shared API protocol still applies; off-profile copied-weight calls require explicit owner/exclusion disposition, not a transfer of process-owned Qwen proof |
| 6 slots | Refill-safe host mapping and drain | Retained slot lifecycle scope; not exercised merely by IQ2 registered slabs. Scope decision for linked off-profile dispatch |
| 7 IQ2 GEMV | Mapping retained through real completion/publication/consumer | C2 P2 decode and F1/F2; numerical scope O1; driver Error remains untested |
| 8 IQ2 GEMM | Valid per-call shape, chunk boundary and terminal conservation | F1/F2 + existing boundary tests; target P2 ordinary path; R1 only for changed post-submit caller mapping |
| 9 IQ2 multi | All mappings resolve/unwind; one command and exact output slices | Gathered D3 accepted; F1/F2 and positive P2 records. No layer-wide fusion claim |
| 10 older GEMM | Shared leases/admission; synchronous terminal ownership | Retain tested shutdown interleaving; no ordinary Qwen dispatch claim. Scope decision rather than redundant target run |
| 11 attention decode | Registered KV/weight lifetime and admitted dispatch | GPU attention not active in pinned CPU-attention profile; prior partial dispatch-race status preserved; exclusion needs approval |
| 12 layer decode | All constituent mappings retained | Off-profile fused layer path; prior partial status preserved; scope decision, not a new PASS |
| 13 MoE sync | All slabs retained, completed result scattered once | Retained backend controlled-MoE case only; generic GPU down not C2 IQ2 gate/up profile |
| 14 clamped MoE | Same ownership/admission with clamped arithmetic | Off-profile partial race case preserved; explicit exclusion required |
| 15 async begin | Completion owns GPU leases; caller handle remains terminally owned | Retained async2 interleaving only; ordinary IQ2 is synchronous. No abandoned-handle support inferred |
| 16 async end/abandon | Exactly one terminal; private result survives until scatter/discard | Retained fault/abandon cases and exactly-one-terminal protocol; off-profile disposition cannot waive shared init/drain |
| 17 matmul | Cached input owner and active-call drain | Reachable dense CPU fallback + F3–F5 backend admission scope; R1 verifies changed Qwen fallback caller only |
| 18 affine | Cached weight/scale/bias owner | Linked qpack/affine dispatch prohibited in effective profile; explicit exclusion, shared admission retained |
| 19 affine slot | Refill-safe slot owner across command | Off-profile; retained slot tests are scoped, not full new-candidate workload coverage |
| 20 norm/add/silu/clamped | Copied host arrays valid until synchronous return | Qwen CPU activation/norm remains relevant mathematically; generic GPU versions off-profile. Do not use generic GPU tests as native CPU graph proof |
| 21 rtop8 | Valid host output and admission | Qwen routing CPU; generic GPU operation off-profile; no target routing equivalence claim |
| 22 GPU KV write/clear | Unconditional refusal without mutation/submit | Accepted refusal, F1/F2; CPU logical KV remains authoritative; no GPU KV repair proposed |
| 23 KDA state/conv/norm/token | Persistent owner valid through command | Generic GPU KDA off-profile; unrelated GLM KDA tests are not Qwen DeltaNet mathematics |
| 24 training | Copied input lifetime/admission | Not target text inference; explicit scope exclusion, no training qualification |
| 25 spinner | Bounded stop/join and shared shutdown safety | Effective spinner/residency/untracked variants off; retain sequential tested case, no new concurrency claim |
| 26 test hooks | Harness-only control, no normal-target forcing | F1–F5 provenance and effective environment; never a production gate bypass |
| 27 CPU fallback owner | Owner spans Metal refusal and CPU read | Accepted process-owned mapping protocol, same-backend owner controls, F1/F2 partial-refusal exercise; R1 refreshes changed terminal caller slice accounting, not real driver failure |

For any scope row the reviewer declines to exclude, stop and name that exact
missing interleaving before expanding a procedure. There is no default order
to redo all 28 entries or launch a model to test shared lifecycle machinery.
Actual device loss/queue Error remains **untested; fail closed on observation**;
a simulated effective Error after actual Completed is not a driver-error PASS.

For exact historical-control resolution in the table: row 1 uses L0
`run_shutdown_regression`; row 3 `run_lifetime_regression`; row 4 the archived
`query-close` case; rows 5/6/17–24 the copied-tensor, teardown-admission,
backend-admission and slot-lifecycle functions in L0; row 10
`run_old_gemm_shutdown_regression`; rows 13/25 the MoE/spinner shutdown
functions; rows 15/16 `async2` and the async transfer/handle/fault functions.
Rows 11/12/14 retain their explicitly partial historical race dispositions.
Rows 2/27 additionally reference `c/tests/test_qwen36_metal_owner.c` and
`test_qwen36_{fallback_owner_observe,registered_fallback_owner}.c` with the
master's accepted process-owned mapping decision. These names identify the
existing evidence to bind; this review does not manufacture a missing
current-source concurrency verdict from source inspection.

## 5. Disposition

The maximum supported claims are local tested IQ2 arithmetic, exact exporter/
capture structure, pinned within-backend repeatability, bounded cold-prefix
preservation/continuation, exercised ordinary D1–D4 execution, and verified
supervision/cleanup. Native full-state mathematics, matched restoration,
upper-context applicability, current C30d runtime accounting and production
privacy remain distinct gaps/dispositions.

Historical v4, swap-growth and WARN failures remain in their original
campaigns. The accepted clean-host P2 result closes its workload questions;
it does not repair old failures or qualify E1. See the
[finite closure proposal](C30E_E1_REMAINING_CLOSURE_PROPOSAL_20261210.md).
