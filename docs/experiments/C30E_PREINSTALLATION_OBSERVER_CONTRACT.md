# C30e — proposed CCTV placement and installation contract

**Review proposal at `8a211db442962260ec4621aa48419c5932ec98bc`.**
This consolidates the accepted read-only pre-installation audit. It does not
qualify E1, approve a model-level numerical policy, authorize target execution
or authorize E2. No source, fixture, model, service, binary or evidence was
changed or run to prepare it. The
[master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) remains the authority for
E1 safety, D1–D4, phase gates and existing evidence; this proposal refines its
observer placement and clock rules for architectural approval. E0 line numbers
are historical; the current-checkpoint source boundaries below govern placement.

## 1. Evidence and claim contract

Organize every captured observation along three **correlated**, not additive,
dimensions:

1. **Logical work:** request/forward/layer/task and row/slice identity; observed
   predecessor publication, task readiness, effective dispatch eligibility,
   parent and state owner; static catalogue edges labelled *inferred*.
2. **Actual execution:** assigned and participating OMP worker/OS thread,
   work shape and elapsed body; explicitly witnessed waits; Metal resolve,
   encode, commit, terminal, output publication, first consumer and discarded
   work; CPU-direct versus successful CPU recomputation.
3. **Resource conditions:** slot and mapped-range lifetimes, registration and
   allocator charge, sampled process/host memory, page activity, pressure,
   contention, and only supported thermal/power readings. Never equate those
   measures with physical residency or causal fault attribution.

Every material fact carries `direct`, `inferred` (with source rule), or
`unknown`/`unavailable` (with reason), plus the scope and validity of its
clock/source. An API declaration, existing counter or requested environment
flag is **not** a validated runtime measurement. A missing event is not a
zero-work observation. The observer must leave the qualified C30d 19-region
ledger and its phase/envelope semantics unchanged.

**Reusable evidence, with bounds.** E0 statically established IQ2 gate/up
only on target layers 0–38, heterogeneous CPU down, and the frozen production
and C30d binaries' `METAL=0` limitation. C30d r2 qualified its 19-region
aggregate instrumentation, not worker scheduling or representative long-agent
performance. E1's retained bounded target diagnostics observed some registered,
completed and consumed IQ2 work in prefill, ordinary decode and controlled
verify; the same-link synthetic profile exercised S=1 GEMV, S=2 gathered multi,
fallback, CPU KV and owner accounting. V2 terminal, scratch reuse, metadata and
registration fixtures have their own narrower scopes. The v17 closeout rechecked
retained r2 timing rows and test-local privacy, **not** target E1 accounting or
production privacy. Full target logits/state, other verification depths, real
device failure and final independent E1 approval remain outstanding. Retain
the observed 2/30 differing cross-backend top choices as negative evidence
against an unqualified strict interchangeability claim. See master
§§3728–3945, 4548–5009 and the
[C30d ledger](C30D_BASELINE_AND_QUALIFICATION.md).

### Common record and conservation rules

All events have schema version, random run/request identity (no prompt/session
derivation), forward, phase (`prefill|decode|verify|maintenance`), layer and row
range as applicable, operation/task and parent ID, producer sequence/drop epoch,
source symbol, timestamp, clock domain, source/validity and observation grade.
Edges name both ends, type (`data|state|barrier|resource|policy`), and whether
observed or static/inferred. GPU records additionally carry device, queue,
command, encoder and dispatch IDs, geometry and pipeline **label/hash**, never
raw input. Keep explicit state owner/generation and disposition. Counts retain
their typed units: logical operations, commands, matrices, output slices,
output-row dots, work rows, bytes and nanoseconds are never substituted.

For complete records, submitted commands partition into completed, error and
unresolved; completed work into published, unpublished and unresolved;
published slices into consumed, discarded and unresolved. A logical success
selects disjoint GPU and CPU slices totalling unique demand. Retry attempts
add physical work but not logical demand. Per-command slices must reconcile
even when aggregate dots happen to match. Unknown or missing terminals and
consumers remain unresolved, not successful. GPU duration is a property of
its producing task, **not** extra CPU parent time; only C30d envelopes enter
top-level phase sums.

## 2. Exact camera placement (future E2 proposal; no implementation)

These are current source-file/function/insertion boundaries. “Direct” means
the stated boundary is instrumentable, not that an E2 observation has already
been validated. The final clause of each row is the **smallest future accuracy
control**, not authorization to execute it. `c/qwen36.c` is abbreviated `Q`;
`c/backend_metal.mm` is `M`; `c/ggml_quants.h` is `G`.

| Dimension / question | Source function and insertion boundary; qualified reuse | Events, identities, units, dependencies, grade, blind spot and smallest control |
|---|---|---|
| Logical: did a request enter, reuse, abort or deliver? | `Q:q36_serve_start()` `11499` → `serve_one_turn()` just after successful start `11759–11767`; cancel `11794–11802`; normal terminal at `11817–11903` (`q36_exec_emit()`). Reuse allowlisted timings and passive `c/tools/serve_observer.py`. | Direct lifecycle begin/terminal, fresh request ID, reuse class, counts, first-emit ns; no wire ID or payload. Rejected start has a refusal, **not** a forward. Client delivery is unknown from engine emission alone. Control: success/reuse/refusal/cancellation, one terminal per accepted request and passive timing reconciliation. |
| Logical: what forward, phase and row/position range ran? | `Q:step_ex_control()` entry `9296`, abort `9395–9413`, exit `9491`; `q36_step_rows()` entry `9560–9563`, layer call `9593–9603`; `q36_spec_step()` `10830` and `q36_spec_rollback()` `10756`. Reuse `q36_prefill_active()` `8895`, C30d phase selector and E1 entry-phase accounting. | Direct forward begin/end/abort, `S`, position and row ranges, transaction/retained-row ID; parent request and predecessor state edge. Capture phase on entry: `S>1` can be mux decode, not necessarily verify. Control: prompt, S=1 decode, S>1 mux decode, S>1 controlled verify and aborted forward label correctly. |
| Logical: which layer and serial glue gated the next? | `Q:layers_forward_control()` before poll/in-norm `8924–8928`, after attention/DeltaNet and first residual `8929–8943`, after MoE and second residual `8960–8981`; close on advance or abort. Reuse catalogue E1 and legacy phase timers. | Direct layer/task envelopes, norm/residual work rows, state generation, next-layer edge only after committed second residual. Uninstrumented glue is unknown rather than attributed to a child. Control: multi-layer and controlled stop visit exactly their actual layers with valid nesting. |
| Logical: ready versus eligible versus assigned? | Producer/consumer boundaries in `Q:attention()` QKV `6655–6657`, KV/traversal `6698–6726`; `deltanet()` projections/recurrence `8498–8512`, `8520–8582`, `8633–8689`; router/experts and head boundaries below. Reuse 70-task catalogue, not its independence claims as runtime evidence. | Direct observed producer publication, eligibility decision, assignment and completion **if events present**; earliest possible readiness from static edges is inferred. Record edge cause, shape/format, slot/backend/policy decision, and explicit non-dispatch reason. An independent calculation may be ineligible or resource-blocked. Control: serial chain, independent ready pair and resource-ineligible pair classify differently. |
| Execution: configured team, actual workers, body, barrier and runnable time? | `Q` GU `7656–7672`, down `7749–7765`, attention row-block `6754–6806`, DN recurrence `8638–8683`, and `G:gq_matmul_act()` `3255–3353` / `gq_matmul2_act()` `3354–3396`: region body entry/exit and **both sides of explicit barrier**. Reuse `Q:q36_exec_worker/end()` `2299–2312`, do not replace aggregates. | Direct configured OMP setting, actual team, participating logical worker plus OS tid, work range/rows, elapsed body ns and barrier-wall wait ns. Body may include memory stall/descheduling; `capacity−body` is neither idle nor recoverable. OS scheduled/runnable time needs separately validated thread-state samples; physical P/E core residence is unsupported otherwise. Accelerate `Q:attention()` SGEMM `6733–6735` is an opaque external-pool envelope, not OMP topology. Control: uneven fixed work/barrier, team/ledger reconciliation and independent thread-state source before claiming scheduled time. |
| Logical/resource: what did routing demand and expert cache supply? | `Q:moe_ex()` router `8011–8015`, routing selection after `8032–8068`; `moe_gq_decode()` chosen/hold `7540–7559`; `moe_gq_run()` grouping `7814–7821`, per-expert `7827–7851`; `expert_fetch()` hit/queued retry/load/publish `6276–6338`; `load_expert_merged()` `5955`. Reuse C30d hold subset and E1 refusal counts. | Direct selected expert/row-pair, format, slot generation, hit/miss, queue retry, load/hold/release and bytes; route→group→hold→GU. Store no logits/router values in CCTV. Hold/fadvise is **not residency**; faults can occur inside compute. Control: hit, miss, pilot-queued and held-slot paths, pairs conserved across grouping, with page proxy explicitly non-attributable. |
| Execution: did gate/up/down execute and which output was actually used? | `Q:moe_gq_decode()` eligibility `7603–7655`, GU `7656–7687`, first activation reads `7689–7698`, down `7714–7770`, ordered accumulation `7772–7788`; `moe_gq_run()` attempted/gathered `7862–7903`, first activation reads `7929–7940`, CPU down and ordered sum `7955–7982`; dense `q36_iq2_xxs_metal_try()` `3396` and `matmul_d()` caller. Reuse E1 `q36_e1_v2_begin_slices/observe/accept/cpu_done()` `248–419` and C30d parent/subsets. | Direct operation/command/slice identity and host first-read boundary; requested/eligible/attempted/refused/completed/published/consumed/discarded/unknown; CPU-direct vs **finished** recompute, matrix and row-dot units. A returned helper or published buffer is not consumption; prior successful GPU work followed by CPU whole-pair redo is discarded physical work. Control: success, second GEMV refusal, later chunk refusal, mixed-format CPU, repeated consumer, scratch reuse and per-command slice conservation. |
| Logical: attention, KV layout and actual GPU-KV relevance? | `Q:attention()` projections `6655–6657`, rounding `6698–6700`, ordinary put `6707–6713`, ring guard/deferred-write path `6703–6722` and traversal; SGEMM `6725–6735`, row-block `6736–6806`, remaining decode/verify traversal. `q36_kv_put/dot/axpy()` `2409–2416` define semantics, **not** per-element logging sites; rollback `q36_spec_rollback()` `10756`. Reuse C30d attention and E1 standalone KV refusal. | Direct bounded logical put/read, f16/layout, rows/positions/bytes, ring ordering, actual GPU API invocation or explicit CPU/refusal, dependency edges. CPU memcpy does not prove GPU semantic compatibility; absent GPU call does not prove irrelevance. Accelerate workers unknown. Control: ordinary/ring ordering and open/closed GPU-KV refusal with unchanged host state, zero submission and complete logical-KV coverage. |
| Logical/execution: DeltaNet recurrence and snapshot ordering? | `Q:deltanet()` projections `8498–8512`, batched conv/rec `8520–8582`, row conv/ring `8593–8607`, per-row rec `8633–8683`, snapshot `8685–8690`, out projection `8715–8719`. Reuse C30d decode/verify rec; `pre_dn_conv` has no legacy emitter. | Direct task/row/block boundaries and owner/state-generation edges; row `r+1` reads carried state from `r`, snapshot before subsequent mutation. No per-cell CCTV. Prefill's absent per-row C30d region is `unavailable`, not zero time. Control: two-row carried-state and snapshot/restore fixture with phase-specific ledger reconciliation. |
| Resource: mapped, registered, resolved, charged or physically resident? | `Q:gguf_zc_init()` `5195`, `q36_iq2_zc_register()` `5253–5351`; `M:stage_registration()/coli_metal_register_ranges()` `1594–1649`, `lease_range()/resolve()` `1706–1736`, unregister/drain `1657–1701`, `coli_metal_mem_info()` `1867–1873`; host `c/tools/serve_observer.py:150–208`. | Direct mapping/range/lease/allocator bytes and process-sample values with source/units; host-wide page-ins, compression, pressure and supported thermal/power are **proxies**. `currentAllocatedSize` is not physical residency; do not add it to RSS or infer an expert page fault from page-ins. Record sample gaps and background co-activity; contention causality unknown without controls. Control: untouched/touched bounded mapping, uncovered/overlap refusal, owner-drain and sample-validity check. |
| Execution: was a Metal command actually run, completed and published? | `M:coli_iq2_gemv_outcome()` `2686–2805`, `coli_iq2_gemm_outcome()` `2821–2914`, `coli_iq2_multi_outcome()` `2926–3036`: around resolve/stage, command/encoder creation, each dispatch `2775`, `2893–2895`, `3014–3017`, actual commits `2780`, `2899`, `3021`, existing wait/status, and after full copy/scatter `2797–2804`, `2911–2913`, `3033–3036`; link to first CPU read above. Reuse typed `ColiIq2Result`, optional `ColiMetalIq2Timing`. | Direct host encode/commit/status/publication/consume markers; command→encoder→dispatch IDs, pipeline, grid/threadgroup, units, refusal. Proposed scheduled callback and command GPU start/end require E3 validation. The existing synchronous wait is **execution behavior**; do not add a wait for observation. Commit→GPU start is not automatically solely queue delay; multi's command interval is not per-dispatch kernel time. Physical GPU occupancy unsupported. Control: two-dispatch/one-command success, early refusal, simulated typed error versus actual status, unknown terminal, unpublished and discarded cases. Do not provoke real device loss merely for a fixture. |
| Logical/execution: did logits feed a sample and output? | `Q:step_ex_control()` head `9465–9491`, mux head `9616–9627`; `serve_one_turn()` sample `11768–11776`, emit `11778–11789`, next forward `11804–11809`, terminal `11810–11903`; speculative settlement `q36_spec_step()`/`q36_spec_rollback()`. Reuse request timers and V2 projection-consumption distinction. | Direct logits-ready→sample→engine-emission→next-forward markers, count/latency only. A consumed projection need not yield a committed token: verify can discard a row. `serve_data()` does not prove client receipt; gateway/passive data is a proxy. Control: ordinary token, cancellation, accepted/rejected verify; schema rejects token IDs and output bytes. |

## 3. Clock-domain correction and numerical validity

**Two different GPU timing surfaces must not be conflated.** Apple's documented
`MTLCommandBuffer.GPUStartTime` and `GPUEndTime` are **host-time seconds relative
to system Mach time**, populated after GPU execution completes. They are not
raw GPU counter ticks. A command may use these after a terminal `Completed`
status without asking `MTLDevice sampleTimestamps:gpuTimestamp:` to calibrate
a device clock. An encoder's raw timestamp counter samples **do** need a paired
host/GPU-clock mapping and uncertainty before cross-domain comparison.

**Proposed implementation contract.**

- Application/CPU events use a single monotonic host clock in `uint64` ns. The
  current `Q:tm_now()` (`2242`) uses `CLOCK_MONOTONIC` and produces double
  milliseconds for legacy accounting; preserve it. The E2 trace's host clock
  must name its actual origin (`CLOCK_MONOTONIC` or Mach absolute) in the run
  manifest, use an integer-ns conversion with recorded `mach_timebase_info`
  numerator/denominator where Mach ticks are used, and record timestamp-read
  precision/resolution. Do not assume two macOS APIs share a zero point.
- Command-buffer GPU start/end use the documented **Mach-relative seconds**:
  read only after completion, check finite, positive and ordered, and convert
  seconds to integer ns with a documented rounding rule and numeric error
  bound. An interval duration may be computed from the two validated values
  in that domain. To place it on the chosen application lane, verify the
  Mach-seconds-to-host-ns origin mapping using bounded, bracketed paired host
  readings taken outside hot loops; record offset/conversion, bracket width,
  timer granularity, quantization/rounding uncertainty and observed residual
  or drift. If the app uses Mach absolute ticks, validate that the API's Mach
  origin matches the declared tick clock; if it uses `CLOCK_MONOTONIC`, explicitly
  establish their relationship. Missing/invalid mapping permits a separate
  command host-time lane and in-domain duration, **not** CPU/Metal overlap,
  scheduled-to-device or critical-path cross-lane claims.
- Raw `MTLTimestamp`/counter samples, if enumerated and supported, carry
  `gpu_device` domain, counter set, sampling boundary, units and validity.
  Bracket paired CPU/GPU samples; fit/check conversion and bound residual/drift
  over the capture. Counter invalidity or unsupported stage sampling is
  `unavailable`, never zero. **This calibration is not a prerequisite for
  using validated command-buffer host-time values.**
- Command host `encode`, `commit`, scheduled callback, completed callback,
  publication and consumption remain distinct. Handler time is not GPU end
  time; the status/terminal and clock error are separate facts. Validate
  impossible order only where both points share a verified clock and account
  for error intervals when comparing them. A multi-dispatch command yields a
  command GPU interval, not per-dispatch kernel time. No command/counter API
  alone demonstrates physical GPU-core/thread occupancy.

**Correction to the E0 proposal:** E0 validator V6's blanket “GPU time valid
only with a calibration record” must be split: command host-time fields require
completion, finite ordered values and a validated origin conversion **only
for comparison with application timestamps**; raw GPU-device counter times
require paired-clock calibration. Likewise V7's lifecycle order is enforced
with uncertainty and optional-field handling, not by comparing unrelated
unconverted timestamps. The master §281–309 and §358–372 should be read with
this correction for the proposed E2 specification; no existing source is
modified by this proposal.

## 4. Material blind spots, confidence and inference limits

Confidence is **scope-specific, not a percentage**:

| Claim | Evidence grade and confidence | Boundary that prevents a stronger claim |
|---|---|---|
| Task legality, format guards and placement anchors | High **static** confidence from current source, E0 tensor directory and C30d catalogue. | Static independence does not show actual readiness, dispatch or speedup. |
| C30d phase/aggregate accounting | High within r2's qualified 19-region/six-request scope. | Body is elapsed work interval, not scheduled CPU; short probes are not long-agent samples. |
| Selected IQ2 GPU execution | Bounded positive E1 target and same-link synthetic evidence; not blanket E1 qualification. | Other shapes, fallback, target effective launch, full state and error cases remain open. |
| Host/Metal clock comparison | Documented command-buffer host-time semantics; proposed conversion is **unqualified at runtime**. | Origin, precision and error must be checked on actual OS/device; raw device counters separate. |
| Resource attribution and recoverable capacity | Descriptive proxies and source edges only; **unknown** as a measured recoverable quantity. | Sampling gaps, shared page cache, external pools, scheduler state and unmeasured contention. |

Ranked interpretation hazards: (1) **capacity minus body is not recoverable
time**; (2) missing or misattributed terminal/consumer/edge changes critical
path; (3) unvalidated cross-clock placement fabricates CPU/GPU overlap; (4)
registration/Metal charge is misread as resident bytes or page activity as
expert-attributed faults; (5) configured OMP team or command interval is
misread as physical CPU/GPU-core occupancy; (6) effective fallback/excluded
paths are inferred from flags or absent events; (7) Accelerate/external
work and sample gaps are silently attributed to the engine.

Configured OMP workers, actual team and participants, and physical 4P+6E
cores are distinct. Elapsed body can contain memory stalls or descheduling;
explicit barrier/lock/dependency transitions measure only their witnessed
waits. OS runnable/scheduled time needs a separately validated thread-state
source; P/E residency otherwise unknown. An apparently idle worker might
have no dependency-ready task, or a task might be ready but not format-, slot-,
policy- or resource-eligible. Temporal CPU/GPU overlap is not causal
independence: demand producer/consumer and owner edges. For recoverability,
the lower bound is zero/unknown without a noncritical ready task, proven
non-conflicting capacity and measured reassignment/synchronization cost.
A graph/resource-constrained counterfactual is only an **upper hypothesis**,
not a demonstrated latency gain. These limitations are acceptable for
explicitly descriptive footage, not for an occupancy, exact paging cause,
per-dispatch device-time or positive recoverability claim.

## 5. Proposed finite E1 qualification contract — **requires approval**

**Evidence-ledger clarification after acceptance of the CCTV design:** the
[final E1 qualification preparation](C30E_E1_FINAL_QUALIFICATION_PREPARATION.md)
reconciles later retained post-submit and V2 fixture results and supersedes
any implication in this section that a *simulated* synchronous post-submit
error still needs a routine rerun. The fixture committed a real command and
observed real `Completed` plus an **injected effective** failure at the
caller; no actual device `Error` was observed. This clarification does not
change the frozen camera placement, clock or E2/E3 design.

### 5.1 Narrow effective capability and execution policy

Propose one hash-bound, native Qwen3.6 text-GGUF CLI/serve **observation
profile**, pinned CPU and pinned Metal-requested arms on the same frozen
target snapshot, inputs/seed, initial state, layout and configured threads.
The target remains 40 layers, 256 routed experts, top-8, IQ2_XXS gate/up
on layers 0–38, non-IQ2 CPU down, layer 39/MTP non-IQ2. Preserve D1 bounded
page-aligned registered ranges and leases; D2 supported gathered multi-row
chunks; D3 gathered multi-dispatch and one-command complete output; D4
per-matrix guard/refusal and full CPU fallback. Keep ordinary single-row GEMV,
any eligible dense `matmul_d`, CPU router/activation/down/residual, CPU KV,
DeltaNet and all applicable shared admission, mapping/slot owner, metadata,
completion, drain, shutdown/reinit and init-failure infrastructure. No
scheduler or capability expansion.

Use the master §4298–4354 effective-profile proposal: Metal-requested arm
with `COLI_METAL_IQ2_XXS=1`, `COLI_METAL_IQ2_ZC_REG=1`,
`Q36_GQ_ZC=1`, `COLI_METAL_IQ2_XXS_BATCH=1`,
`COLI_METAL_IQ2_FUSE_GU=0`; CPU arm requests no Metal IQ2. Keep
`Q36_EXP_I8` off, CPU f16 KV, fixed standard router policy, fixed workload
modes and non-inherited allowlisted environment. Ordinary paired arms have
lookup/MTP disabled; no force/diagnostic hook. Attest **effective** mapping,
registration, guards and actual command terminal/consumer, not flags or
self-asserted manifest alone. A safe CPU fallback is permitted execution
behavior but not positive mapped Metal evidence; unexpected fallback
invalidates the claimed positive arm and needs disposition. Retain distinct
outcome bins, no false “zero work” for missing evidence.

**Pinned means a qualified effective path and failure policy, not a claim of
cross-backend interchangeability.** CPU and Metal arms are independently
compared with mathematical references and each arm is assessed for
same-profile reproducibility. A refusal or device error must discard
unpublished/inapplicable work, prevent duplicate consumption, complete
safe CPU recomputation under an approved state boundary or fail closed; do
not silently change backend for a live committed state. Cross-backend output
and state comparison is still required by the E1 target obligation even
though dynamic CPU↔Metal alternation is **not** proposed or qualified.
An unresolved strict cross-backend discrepancy is a gate failure unless a
separately justified, pre-approved model policy resolves it. Preserving
the normal speculation safety gate is unconditional.

| Proposed deferral/exclusion | Status for architectural approval; smallest binding control |
|---|---|
| Optional **layer-wide** gate/up fusion | Gathered D3 multi remains mandatory; layer-wide path deferred. **Explicit scope interpretation/revision required** if original D3 meant layer-wide fusion. Effective `FUSE_GU=0`, synthetic S=1 GEMV and S>1 gathered multi, with no layer-wide entry. |
| IQ3/IQ4/Q3 target down (D5) | D5 never authorized; CPU down remains in scope. No new scope revision to keep it deferred. Bind target per-layer formats and ineligible-down CPU/no IQ2 command. A hypothetical IQ2 down synthetic test is API coverage, not D5. |
| Standalone GPU KV write/clear | Approved refusal, CPU KV authoritative; E4 determines relevance and E4.5 repair only if separately approved. No scope revision for the existing deferral. Open/closed refusal with unchanged state and no command. |
| qpack/affine dispatch and alternate tiers/adapters | Proposed **explicit capability-profile exclusion requiring approval** because qpack symbols/objects can remain linked. Reject forbidden effective configuration before launch, verify source/link reachability and positive retained IQ2 path. Linked/init/metadata and any reachable shared safety are **not excluded**. If reviewers require these executions in E1, this profile must be revised, not labelled passed. |
| Generic async MoE, fused GLM/layer/attention, unrelated training and device operations | Proposed **explicit applicability/exclusion decision requiring approval** for Qwen target dispatch only. Negative effective-path/call-graph control; keep init, shared admission/leases/retirement/async-owner progress where reachable. A GLM numerical issue is not target parity evidence; an applicable shared lifetime defect cannot be waived. |
| Spinner, residency-set/untracked hazard variants | Exclude by fresh-process allowlist and effective init evidence; **profile approval required**, no shared initialization failure waived. Do not infer inactivity from zero IQ2 counts. |
| Normal Metal lookup/MTP speculation | Continue safety-gate refusal; no implicit verify coverage. Separate controlled verify **requires distinct authorization** without removing or overriding the normal gate. If no safe controlled path can be qualified, mark verify incomplete/blocked and seek explicit E1 scope disposition; do not pass it by absence. |
| Dynamic CPU↔Metal alternation and permanent placement | Defer dynamic alternation as an **explicit E1 execution-policy scope decision**; it is not needed to observe pinned paths or for CCTV installation. No assertion of interchangeability and no C31 policy. If E1 originally requires interchangeability, approval of the narrowed scope is mandatory; a pinned success does not silently satisfy it. |

### 5.2 Qualification matrix and exact pass/fail conditions

The **smallest target pack is not another unscoped first-prefill run**. First
independently bind the final candidate to the retained focused fixtures,
v12/v17 source/build differences, target diagnostic artifacts and 19-region
r2 evidence, row by row. Rerun only an uncovered row or changed-source
control, with its original safety/monitor limits. A named independent reviewer
or user-controlled evidence authority must authenticate the final effective
binary/source/object/link/configuration, target GGUF/snapshot, trace, output
and cleanup; hashes and author-supplied `passed` fields alone do not do so.

| Gate | Minimum remaining target/control evidence; acceptance and explicit failure |
|---|---|
| Machinery and outcome | Finish exact-candidate D1–D4/source-call-graph/owner/free-unmap, applicable shared rows, coherent stats, closure, terminal and no-orphan owner/progress map. Reuse accepted registration, retired lease, synthetic profile, **executed** synchronous post-submit simulated effective failure, pre-submit and V2 controls where applicable, subject to final candidate/evidence binding. Those fixtures show terminal-before-release, no false publication/consumption, CPU completion and phase/command/slice accounting in their tested cases; **do not automatically repeat them**. Typed/simulated terminal-error classification is not proof of physical device loss; label real loss untested and define fail-closed disposition. Do not provoke actual device loss. All applicable safety rows must be passed, independently ruled inapplicable under an approved scope, or remain blocked. |
| Mathematical references | Preserve existing IQ2 `max_norm = max|actual−ref|/(max|ref|+1e-12)` **per-case** integer reference `≤1e-5`, f32 `≤0.01`, batch-one byte identity and sole approved 256×1 exception (master §4356–4369). Reuse actual captured packed inputs, independent integer reconstruction and high-precision scales; report quantization separately. For claims about SwiGLU, CPU IQ3 down, ordered sum/residual, require independently justified component references; do not transfer IQ2 limits. Invalid or missing independent oracle fails that specific arithmetic claim. |
| Pre-registered ordinary target workload | Reuse `c30d_workload.py` as **one** slice (8-token warm-up, three 192-token pattern and two 96-token natural requests, independent empty cache/session nonce), not the whole qualification. Add **two independently selected fixed prefixes** (clear and near router/token margin), each cold and matched logical-reuse checkpoint, and a pre-declared upper-context checkpoint and prompt lengths. Cover applicable prefill/decode and first continuation. Do not claim upper-context or reuse from short C30d requests. No more target arms than needed to cover this finite matrix; an incomplete cell remains incomplete. |
| Pinned CPU and Metal-requested ordinary arms | Fixed binary/input/seed/state/layout/threads and effective path; normal speculation gate, lookup/MTP off, no force. Target positive metal requires bounded mapping and registration, eligible actual IQ2 commands through commit, `Completed`, complete publication, **first consumer**, plus explicit per-operation fallback/refusal and CPU recompute. CPU arm separately proves its selected path. A `METAL=0` binary, flag-only arm, silent fallback, missing terminal/consumer or excluded entry does not pass. Record 19 C30d regions and phase/envelope/no-double-counting on the target records. |
| Reproducibility versus model acceptability | Two identical executions **per pinned backend/configuration** for each advertised ordinary path, cold and reuse, including full logits, ordered routing, state and tokens at matched semantic checkpoints. Any advertised byte-exact reproducibility has zero mismatches by definition. Separately compare both implementations with approved full-model reference/acceptance policy: finite full logits and decisions, router IDs/order/weights, live K/V and DeltaNet rec/conv across layers/positions, first continuation. No nonzero model tolerance is approved; existing 2/30 top-choice disagreement defeats an unqualified strict cross-backend decision-equivalence pass. Approve exact reference/requirements or justified limits **before** a new target comparison; otherwise record `blocked`, not `passed`. |
| Speculative transaction — separate | Ordinary target arms do **not** qualify Metal verify. Normal gate refusal is a negative control. Only with its own reviewed authorization and safe procedure: separately qualified same-backend verify shapes, no draft, all accepted, zero accepted, every interior retained depth through declared maximum, repeated reject→accept and subsequent ordinary continuation; use a bounded state fixture for the 35 `(drafts,accepted)` combinations at seven-draft maximum rather than 35 model loads, and only the smallest target cases required by pre-registered prefixes/contexts. Require exact committed tokens/rows/positions/generations/RNG metadata, no reachable rejected state/double publication, byte-exact snapshot restoration where claimed, and separately assessed pre-rollback surviving row and settled state under approved reference policy. If normal gate cannot stay intact, **do not execute**; declare verify obligation blocked and request explicit disposition. |
| Resource, provenance, privacy, cleanup | Before any **newly authorized** full target arm: free memory ≥40%, absolute swap ≤2600 MiB and no stale target/service fixture process; stop at free <20%, **absolute** swap >2900 MiB or runtime >120 s. Stop and abort remaining arms on device `Error`, queue loss, correctness mismatch, process/restore instability, loss of safety-critical readings or drops above the **pre-agreed** trace-completeness threshold; preserve partial evidence but never claim pass. Never run two large model instances or dynamic alternation. Independently review actual emitted values against privacy schema, C30d phase ledger, identities and effective launch; archive private hashes, registration intervals, command/slice and state evidence and restoration. Bounded fixture gates retain their separately documented thresholds; do not substitute them for full-target admission. |

Before target execution the architectural reviewer must decide **the model-level
reference and pass policy, the maximum/context/coverage cells and the observer
drop threshold**. These are pre-registration decisions, not measurements to
retrofit. If no justified nonzero model/state budget is approved and the
strict cross-backend requirement fails, E1 cannot be qualified under that
requirement; report failure or explicitly approve a changed capability/quality
scope. A pinned-policy proposal alone does not prove model-state acceptability,
nor waive controlled verification if it remains applicable.

## 6. CCTV installation and research gates

| Gate | Required deliverable and pass condition | Does **not** have to decide |
|---|---|---|
| **E1 machinery and target qualification — before E2 approval** | Independent, hash/effective-path-bound D1–D4 and applicable shared-safety matrix; complete typed terminal/consumer/fallback, CPU/Metal ordinary, mathematical references, model output/live state, C30d/privacy, resource/cleanup, and separately authorized verify or **explicit approved change of applicable scope**. Reviewer records pass/fail/incomplete for each cell and approves E1 and E2 start separately. | Actual recoverable capacity or future C31 placement. |
| **E2 implementation — only after E1 review/approval and E2 authorization** | Disabled-by-default single schema across three dimensions; per-thread bounded rings and bounded completion queue, stable IDs/parent/deps/state-owner and per-producer sequence/drop markers, byte/event/time budgets, collector/export plus human ledger, privacy allowlist, validated clock-domain contract, C30d compatibility. Deterministic positive/negative fixtures: CPU chain and independent-ready/resource-ineligible pair; OMP barrier/uneven work; Accelerate opaque pool; S=1 and supported/unsupported S>1; init/range/fallback; CPU-KV/ring and GPU-KV refusal; partial GPU then CPU redo; completed-unpublished, published-discarded, missing/duplicate/misattributed/out-of-order IDs and per-command slice reassignment; missing clock mapping, invalid counter, overflow, cancellation/rollback and parent/child no-double-count. Missing mandatory edges/drops force `complete_for_critical_path=false`. Observer-off makes no state change; no new sync purely for trace. **Implementation fixture success is not runtime qualification.** | Representative long-context bottleneck, actual page-fault owner or GPU occupancy. |
| **E3 observer runtime qualification — separately authorized** | Isolated side process and clean restore; effective identity and positive CPU/Metal target paths; device/OS enumeration and command host-time validation; raw counter calibration only if used; actual sequence/completeness, resource sample and privacy-value review. Compare equivalent observer-off/light/detailed requests for correctness, latency distribution, overhead, drops and perturbation; never mistake flag-only or silent fallback for GPU participation. Every newly claimed prefill/decode/verify path must meet its existing numerical/state gate. E3 smoke remains diagnostic. | Controlled A/B performance conclusion or C31 redesign. |
| **E4/E5 research — later authorization and observer approval** | E4 matched/interleaved CPU/Metal controlled footage, KV relevance and optional E4.5 gate; E5 approved real-agent/uncontended-versus-concurrent footage and conservative critical-path/recoverability assessment with bounds. Unsupported facts and coverage gaps stay visible. Review before C31 decision. | No observer installation prerequisite is to demonstrate a future optimization win. |

### E2/E3 validator failure semantics

Reject missing/duplicate/foreign IDs, cycles, invalid parent ownership,
impossible causal phase/order, per-producer sequence gaps without drops,
double-counted parent/child work, mismatched C30d call/envelope relations,
invalid clock conversion, per-command slice misattribution or overflow of
cumulative units. Asynchronous collector order need **not** equal causal
timestamp order: verify producer sequence and explicit edges, not JSONL line
order alone. Unknown external-pool work, absent OS scheduling or invalid
counter is declared, not synthesized. If required events are lost, continue
only as descriptive footage with `complete_for_critical_path=false`; never
publish a recoverable-time bound from such a trace. Compare observer
off/light/detailed for perturbation; declare a threshold and acceptance
before E3 measurement. Traces must not contain prompt/completion/tool text,
token IDs, credentials, raw user content, absolute model paths or inherited
environment dumps. Any actual-value privacy leak fails qualification.

## 7. Decisions requested at architectural review; stop

1. Approve/revise this three-dimension placement, common identity/disposition
   schema, descriptive-versus-critical-path gate and **corrected** command
   Mach-host versus raw GPU-counter clock contract.
2. Approve the effective pinned CPU/Metal-requested Qwen capability profile
   and explicitly adjudicate **each** exclusion above, especially whether
   layer-wide GU fusion requires a D3 scope revision, linked qpack/affine and
   generic async applicability, and deferral of dynamic alternation. No
   reachable shared infrastructure or D1–D4 obligation is silently waived.
3. Appoint the independent E1 evidence authority; approve exact full-model
   reference/acceptance policy and transaction coverage **before** any new
   target result. Decide whether strict cross-backend model equivalence remains
   mandatory; if so, current contrary evidence means E1 remains blocked
   unless resolved, not that pinned execution automatically passes.
4. Decide the disposition if separately authorized controlled Metal verify
   cannot be safely qualified while preserving the normal speculation gate:
   retain E1 as blocked or expressly revise applicable scope. Do not infer
   approval from a no-draft negative control.
5. Pre-register target/context cells, E2/E3 coverage and overhead/drop
   thresholds; authorize any future target or fixture execution and later E2
   work **separately**, after the corresponding safety and review gates.

**Current disposition: specification proposed for review; E1 unqualified.
No E2 installation, target execution, C31 or Hy4. Stop here.**
