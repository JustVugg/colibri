# C30e — CPU + Metal execution surveillance research specification

**Current E1 disposition — 2026-12-11:** independent architectural review accepts
scoped E1 qualification within the approved ordinary pinned CPU/Metal observation
profile. All executable workstreams (V5, P2, R1a, R1b, R2/R3a V3 recovery,
R3b) are complete and accepted within their tested scopes. Ten valid arms and
32 equal comparisons are accepted. The historical lifecycle investigation across
`5e166d77` → `1c511eb6` → `8ae111e2` for three source files is complete with
all eight lifecycle properties resolved to verified dispositions and retained
evidence bindings.

**Accepted final bindings:**
- Recovery ledger SHA-256: `6e4279c3f9e43ebc54f5343aa6f09459ccac11de5a8f2488f8f69936f5ba9547`
- Final comparison report SHA-256: `286b1f1297c2a154f9f87752128a5df93e61835a6e01140b7a1f960313ae4670`
- Historical lifecycle investigation evidence record: `C30E_E1_HISTORICAL_LIFECYCLE_INVESTIGATION.md`

**Final E1 verdict: QUALIFIED WITHIN THE APPROVED ORDINARY PINNED CPU/METAL OBSERVATION PROFILE.**
No mandatory ordinary-profile engineering obligation remains unresolved. No
additional experiment is required. E2 is eligible for separately authorized
implementation; do not begin E2.
The [consolidated acceptance ledger](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md),
[offline native/C30d/privacy review](C30E_E1_OFFLINE_CLOSURE_REVIEW_20261210.md)
and [finite closure proposal](C30E_E1_REMAINING_CLOSURE_PROPOSAL_20261210.md)
supersede older status and proposed-next-run descriptions below. This update
is offline documentation only; no implementation, execution, E2 or C31.

**Pre-installation specification consolidation (proposed for independent
architectural review at `8a211db442962260ec4621aa48419c5932ec98bc`):**
[C30e CCTV placement and installation contract](C30E_PREINSTALLATION_OBSERVER_CONTRACT.md)
is the source-bound camera matrix, corrected clock-domain contract, finite E1
qualification proposal, and E2/E3/E4/E5 gate checklist. Its proposed capability
exclusions and pinned execution policy require explicit approval; they do not
silently amend D1–D4, shared safety, numerical/reference policy, or the
speculation gate. **E1 remains unqualified; the prior v4 full-target
authorization is spent; E2 has not begun.** This master remains the decision
authority.

**Historical E1 checkpoint — v5 initial campaign complete (2026-12-08):**
direct user authorization covered CPU and Metal at ends 8, 9 and 37, two
independent repeats each. All 12 sequential supervised arms passed structural
capture and effective-execution checks; all six within-backend whole-capture
repeat pairs are SHA-256 exact. Metal dispatch/completion/publication/consumption
accounting reconciles per phase, and every owned process group was cleaned up
without signals or survivors. Minimum free memory was 23%, peak absolute swap
263.8125 MiB; no stop gate fired. The private reconciliation report is at
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261208-v5/campaign-reconciliation.json`
(SHA-256 `505e85fc2bf1003629b7c071ea14d546f912619767fdf3dab908b7f2ee574c4d`).
The failed v4 campaign and its evidence remain unchanged. This bounded result
does **not** close native mathematical state correctness, continuation/reuse,
parallel-prefill, additional-prefix/context or C30d applicability obligations;
cross-engine numerical/state differences remain diagnostic only. **E1 remains
unqualified. Stop for independent review; no further launch, service start, E2
or C31 is authorized.** See the
[v5 preparation closeout](C30E_E1_TARGET_EXECUTION_PREPARATION.md#9-authorized-v5-target-campaign--complete-not-final-qualification)
for arm-level evidence and the
[historical offline review](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md#6-historical-offline-review-and-conditional-closure-matrix).

**Historical offline review after the v5 closeout (no new execution).** All 12 retained
captures were revalidated against their per-arm manifests and the accepted
reconciliation; six repeat pairs remain byte-identical. Within each backend,
the first eight logical K/V positions are also byte-identical across ends 8,
9 and 37. These are structural and prefix-consistency results, not a
mathematical proof of the captured states. The older selected-operation oracle
remains scoped to its recorded layer-0 IQ2 inputs. C30d r2 remains valid for
its historical side-engine scope, but its source identity does not match the
v5 candidate; production evidence privacy is unqualified. The remaining matrix is separated: P2 is not independently frozen; four
S=64 parallel-prefill arms and four cache-disabled end-192 cold arms remain
preparatory only. Cache reuse requires a separate supervisor/profile adaptation
and is not launch-authorized. No tooling or evidence artifacts were changed,
and no new launch is authorized.

**Final E1 qualification preparation at `88a77b45`:**
[bounded evidence reconciliation, proposed pinned capability scope and finite
conditional execution matrix](C30E_E1_FINAL_QUALIFICATION_PREPARATION.md).
**Architectural scope decision after `92734fa5`:** initial E1 observation
qualifies **ordinary pinned CPU and Metal-requested execution independently**.
Retain D1–D4, gathered multi-dispatch, applicable shared safety, independent
IQ2 mathematical limits, model correctness and complete live-state integrity.
Controlled Metal speculative qualification and dynamic backend alternation
are **deferred, not qualified**; preserve the normal speculation safety gate.
Fusion, GPU down/KV, alternate adapters and execution orchestration are not
implicitly qualified. Capability enhancement and orchestration belong to
evidence-driven C31, not this E1 readiness work. The
[ordinary E1 readiness and candidate binding](C30E_E1_ORDINARY_READINESS.md)
supersedes the older proposed verify gate and matrix in the preparation note
for the **initial observation scope**. CCTV placement remains frozen. E1 is
unqualified until independent approval; no E2/C31/Hy4 work is authorized.
Independent architectural review has accepted the CCTV **placement design**;
the separate E1 capability exclusions, model/reference policy, controlled
verify disposition and qualification procedure still need approval. Later
post-submit simulated-error, ownership and V2 controls are reusable within
their proven scope; a real Metal `Error` was not observed. The old E1
qualification inventories below are historical snapshots, not instructions
to rerun controls that later passed. **E1 remains unqualified; the previous
full-target authorization is spent.**

**Current E1 handoff (2026-12-04):** The
[same-link synthetic dispatch control](#e1-same-link-synthetic-profile-control)
follows the independently accepted focused V2 corrections. Real bounded Qwen
GEMV/gathered multi execution and output consumption are now observed; this
does not authenticate a target CLI/serve launch, device fault or numerical
policy. Profile exclusions and capability scope still need independent
decisions.
**E1 remains unqualified.** The full-target diagnostic authorization is spent.

**Accepted model-free qualification capture fixture (2026-12-08, at
`72ea960de01acd0bc1fd00de901f1968a8c4142f`):** independent architectural
review accepted the bounded fixture PASS reported at this HEAD **within its
tested scope only**. `python3 -m unittest c.tests.test_c30e_e1_qual_capture -v`
ran under the fixture monitor (admission 86% free, 0.00 MiB swap; stop free<20%,
swap growth>256 MiB, missing readings or 30 s): one test `OK`, exit 0, no stop,
2.13 s wall, minimum free 86%, swap growth 0 MiB, 7 samples, zero deadline
misses, no signals or surviving owned children. A second monitored offline
validator arm covered the same model-free writer: exclusive creation (rewrite
aborted), 18-record/580-byte canonical coverage, storage preflight with 256 MiB
reserve, two independently written byte-identical captures
(`6dba8fa72e54b41c038287c46e33971be3a2f114dc138d7d34867012f4488b6d`), same-file
comparison refusal, and altered-logit detection (`6a8e3c5a9b3a26aa32cffffed03d3ab477b4b58405600cba43fb6f4880bcc2c5`,
`pinned repeatability mismatch`). All 16 recorded checks passed; the reconstructed
manifest was reconciled against the original stdout/memory logs and file hashes.
Complete evidence is preserved outside Git at
`/Users/creemac/colibri/c30e-e1-evidence/safety/qual-capture-fixture-20261208-v1/`
(`result.json`, `reconciliation.json`, `hashes.txt`, original logs and captures).
This acceptance does **not** qualify a target arm, the supervised runner, the
build-gated engine, model numerics or live state; E1 stays unqualified and no
target/service launch is authorized by it.

**Final target-execution preparation (2026-12-08; still no launch):** the
[ordinary target execution preparation](C30E_E1_TARGET_EXECUTION_PREPARATION.md)
records the accepted fixture archive, a supervised clean-environment runner
qualified by bounded model-free controls, and both compile-gated diagnostic
engines built and hash-bound under monitored admission (frozen `c/qwen36` and
`c/qwen36.c30d` unchanged). It defines a finite 12-launch ordinary CPU/Metal
matrix (zero launches currently authorized). The separate
[model-reference and numerical acceptance policy](C30E_E1_MODEL_REFERENCE_POLICY.md)
proposes five distinct verdicts and derives bounds from an independent
reference rather than from historical CPU/Metal disagreement. No model load,
service start, E2 or C31 is authorized; controlled Metal speculation and dynamic
alternation remain deferred and the normal speculation gate is preserved.

**Focused corrections accepted for review (2026-12-08):** the
[target execution preparation](C30E_E1_TARGET_EXECUTION_PREPARATION.md) now
records campaign-wide abort protection and single-arm ownership across fresh
evidence directories, reconciliation of the actual `c/qwen36.c` digest
(`9f1bc003…`) and Metal qpack linkage, and separation of structural capture
validity from effective Metal execution evidence. The
[reference policy](C30E_E1_MODEL_REFERENCE_POLICY.md) uses the sufficient rule
`margin > 2·B_logit` and distinguishes selected-operation oracles from the
full-model reference. The 12-launch matrix is a bounded initial campaign, not
complete E1 coverage; parallel prefill `S>=64`, second prefix, reuse,
upper-context and C30d obligations remain explicit gaps. No target load or
service start is authorized.

**Second focused handoff (2026-12-08; subsequently accepted by static review):** review of
`cc1b4e02` accepted the provenance, rank-margin and coverage corrections. The
[preparation record](C30E_E1_TARGET_EXECUTION_PREPARATION.md) now documents
lock-before-ledger ownership, durable terminal verdicts and fail-closed
interruption, plus execution evidence derived directly from the retained
engines' monitored process logs. Bounded model-free controls passed; no
engine rebuild was needed. Eight specs pass non-launching validation; the
four v3 end-38 specs were blocked because the frozen prefix only reaches end 37.

**Final target-authorization handoff (2026-12-08):** independent static
review accepted the focused campaign-safety and execution-evidence corrections
in `a1afa04a`. The [v4 matrix](C30E_E1_TARGET_EXECUTION_PREPARATION.md#4-bounded-initial-ordinary-campaign-12-authorized-stopped-after-first-attempt)
uses ends 8, 9 and 37 on the original frozen prefix and counts layer 39's
CPU IQ2_S route records. All 12 specs passed non-launching validation.
The [numerical reference assessment](C30E_E1_MODEL_REFERENCE_POLICY.md#7-reference-assessment-for-the-exact-gguf)
identifies installed upstream llama.cpp CPU `b10809` as the strongest
independent candidate. Exact-input exports, on-host feasibility and signed
full-model bounds still need approval. The historical Colibri CPU output is
regression evidence. **Zero target launches authorized; E1 remains unqualified.**

**Independent reference collection (2026-12-08; accepted and closed):**
the approved upstream llama.cpp CPU `b10809` candidate completed the second
monitored exact-input replay after the 64/256 context configuration was
approved. Both replays exported full logits and all 40 layers' selected
routing for ends 8, 9 and 37, with no safety stop, 79% minimum free, 0 MiB
swap and no survivors. Offline reconciliation found **exact** repeatability:
all logit rows, ordered expert IDs and routing weights byte-identical, so
`D_ref = 0` within this reference. The reference top ID at end 8 is 34 versus
16 in both historical Colibri arms; the near-tie is documented with retained
checkpoint evidence and no inferred tolerance. See the
[collection](C30E_E1_MODEL_REFERENCE_POLICY.md#8-completed-llamacpp-reference-collection),
the [end-8 investigation](C30E_E1_MODEL_REFERENCE_POLICY.md#9-offline-investigation-of-the-end-8-disagreement)
and the [proposed final native acceptance matrix](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md).
Signed full-graph bounds and aligned independent live-state export remain
**unresolved cross-engine research**; they are not prerequisites to collecting
native execution evidence and are not passed. Strict same-ID is not a native
alternative gate. Complete native state math, structure and continuation
remain mandatory; repeatability alone does not prove correctness. The
leading end-8 candidates are relatively close, but the unfiltered
full-vocabulary softmax does **not** show a nearly flat distribution or
qualified native sampling probabilities.

**Authorized native v4 campaign — stopped at its first arm (2026-12-08):**
read-only candidate/artifact/spec/storage/admission binding passed 112 checks;
the 12 original launches were authorized only as an initial evidence campaign.
The one-off launcher selected `/usr/bin/python3` (3.9.6), which lacks
`os.waitid`. The existing runner spawned the CPU end-8 child, then its
memory monitor failed before periodic sampling or verified cleanup. The
campaign left `active.lock` and a `started` row; **1 attempted, 0 valid, 11
not launched**. The capture is structurally complete (1,024 records /
67,065,920 bytes) but is **unqualified partial evidence**. The process later
exited; a subsequent check found no survivor, 77% free and 0 MiB swap, which
cannot replace missing continuous monitoring or cleanup verification.
Preserve the failed ledger and private incident evidence; no resumption or
further target launch is authorized. See
[preparation §7](C30E_E1_TARGET_EXECUTION_PREPARATION.md#7-read-only-applicability-and-first-arm-safety-incident)
and the [native acceptance proposal](C30E_E1_FINAL_ACCEPTANCE_PROPOSAL.md).
No inference service, production behavior, CCTV placement or speculation gate
was changed. **E1 remains unqualified.**

**Supervision-only correction and v5 preparation (2026-12-08; review pending):**
the v4 failure was an interpreter/capability and cleanup-path failure, not
evidence of a model defect. Target mode now pins the resolved Python 3.14.8
executable and SHA-256, refuses missing Darwin `waitid`/`WNOWAIT` before
engine launch, and behaviorally probes non-reaping waits with a model-free
child. Unexpected post-spawn monitor exceptions take the same anchored
owned-group emergency cleanup path; an uncertain cleanup fails closed and
blocks later arms. Existing gates and diagnostic binaries were not changed.
Under the exact interpreter/target-style environment, **21/21 focused
model-free controls passed**; the outer monitor and a separate group query
verified no owned survivors. The fresh private v5 campaign has **12
unlaunched original cells**, 60/60 changed-supervision/new-identity checks,
and no created ledger/lock. The failed v4 ledger, lock and partial capture
are preserved unchanged. See
[preparation §8](C30E_E1_TARGET_EXECUTION_PREPARATION.md#8-focused-supervision-repair-and-fresh-unlaunched-campaign-review-pending)
for the pinned executable, hashes and qualification evidence. **No target
authorization; E1 remains unqualified. Stop for independent review.**

**Historical resume anchor (2026-12-04; checkout verified at `82f67777`):** branch
`feature-IQ2_XXS`, HEAD and remote
`82f67777041b8c3b00af461a0b436c81fd880336`. Pre-existing untracked artifacts
remain untouched. E0 is approved static evidence. **E1 remains unqualified**;
E2 and C31 have not begun. Existing
fixed-token evidence locates the earliest observed difference at target layer-0
IQ2 gate/up output from identical inputs and quantized activations; that does
not establish a Metal correctness failure or explain the earlier free-generation
divergence. Matched fixed-prefix work reproduces a material Metal
speculative-versus-ordinary state/token difference; the layer-0 discrepancy is
an observation, not a root cause, and operation-level tolerance does not qualify
model state. No kernel repair or tolerance change is justified. The target
CLI/serve ownership gate is approved only within its process-owned,
no-concurrent-destruction contract. The preflight trust boundary is now resolved
as a fail-closed input validator (not a qualification authority). The user has
authorized one bounded diagnostic target instance, but the 2026-12-04
resource/preflight check stopped execution before model load; see the latest
continuation below. An independent double oracle over the
**actual** layer-0 gate weights and exact recorded codes/scales places both CPU
and Metal within ~2e-7 relative of the true dot for that recorded operation;
reduction-order rounding is a supported explanation of that small discrepancy,
not proof that downstream divergence is benign. The material divergence is
consistent with invocation/backend-selection amplification, not proof of an
arithmetic defect. The
runtime mux attribution, independent review, numeric KV/DeltaNet state bounds,
other rejection depths and speculative qualification remain open. Preserve the
Metal speculation safety gate, frozen artifacts and GLM/KV deferrals; do not
begin E2 or C31.

**Historical E1 lease handover:** E0 is **approved
static evidence**; E1 is **active but safety-blocked**; E2 has **not begun**.
The initial lease handover is implemented only as a focused candidate and has
one controlled IQ2 registration race regression.  It is not independent E1
qualification: CPU-fallback caller ownership, async-abandonment/fault coverage,
shutdown/reinit races and the remaining required matrix are still open. This file is the
authoritative, living entry point for Terra.  E0 remains the supporting
capability evidence, not the decision authority; consult its linked sections
below rather than copying its tables here.  This handoff includes limited Metal
capability development. The user subsequently authorized backend-wide lifetime
repair, isolated builds, deterministic regression tests and bounded E1
qualification. It does not authorize a scheduler redesign, permanent placement
policy, server restart, model download, or service modification. C31 is
architectural **development only after** the C30e evidence is reviewed and
approved.

**Deferred capability: standalone GPU KV write and clear.** Both public calls
must return unavailable without touching host state or submitting work. The
former encoders had invalid shader bindings, destination-range errors and
missing host write-back (row 22). Keep the CPU paths. This exception covers
only the two standalone entry points; E1 still requires KV/DeltaNet state and
rollback correctness. Zero GPU calls are expected and say nothing about Qwen
workload relevance.

**Research sequence:** E1 safety and correctness → independent review and
approval → E2–E3 unified CCTV installation and qualification → E4 first formal
controlled footage and KV relevance assessment → E4.5 repair, independent
qualification and paired replay **if relevant** → E5 real-agent footage,
analysis and C31 recommendations → E6 record continuing deferral **if relevance
was not established**. Later phases remain subject to their authorization gates.
E1 fixtures, development captures and E3 smoke are diagnostic footage, not
formal comparative research evidence.

**Purpose.** Build a privacy-preserving, opt-in "CCTV" observer that reconstructs
what the CPU and Metal GPU actually did for a request. It must answer whether an
apparently spare worker/GPU interval is ready, blocked, resource-constrained, or
genuinely recoverable—not merely show aggregate utilisation. It is deliberately
separate from the current passive serving observer, while retaining C30d's
phase-correct ledger as an input and compatibility baseline.

## Start here: the bounded work package

1. **Inventory before instrumenting.** Make a source/capability table for the
   current checkout, C30d r2, Metal device/SDK APIs, and the exact operations
   that can really dispatch native IQ2_XXS. Do not infer dispatch from an
   environment flag.
2. **Clear the E1 lifetime-safety gate, then develop and independently qualify
   feasible Metal capability.** Confirm registration ownership/lifetime,
   shape limitations and relevant multi-row support before full surveillance;
   retain CPU fallback and the original baselines.
3. **Define one trace schema and one correlation model.** Implement passive,
   bounded event production first; preserve the existing 19-region C30d output.
   Record logical work, CPU scheduling, command-buffer lifecycle, and explicit
   unknowns without double-counting parent/child work.
4. **Qualify with deterministic fixtures and negatives.** Prove disabled,
   fallback, unsupported-shape, dependency, and drop/overflow behavior before
   any real-agent run. A GPU-enabled smoke must positively prove a device
   dispatch/completion, not just `COLI_METAL_IQ2_XXS=1`.
5. **Only after appropriate authorization**, collect controlled CPU-only versus
   Metal-enabled evidence and then real Brewer tool-driven sessions. Produce an
   expert assessment that ranks next C31 candidates or says that the evidence is
   negative/unknown.

**Stop points:** review the capability matrix and development proposal; review
independent capability qualification before intensive surveillance; review observer
qualification before controlled or real-agent experiments; and stop before any
permanent placement, scheduler redesign or correctness-contract change. Missing mandatory evidence is
a failed gate, never a silent fallback or an optimistic result.

## 1. Scope, non-goals, and decision questions

### In scope

- Request/forward/row/layer/task causality across prompt prefill, ordinary
  decode, and speculative verification.
- Logical OpenMP worker assignments and OS-thread scheduling evidence; work
  amount/shape, begin/end, ready/dispatch/completion, barrier, blocking, and
  dependency transitions.
- Metal queue, command-buffer, encoder/dispatch, kernel and threadgroup records
  to the degree APIs and runtime capabilities expose them; GPU execution,
  command submission/queue delay, CPU/GPU overlap, and supported counters.
- Memory/resource attribution where supported: unified-memory pressure,
  page-fault/VM signals, bandwidth/contention proxies, thermal/power state, and
  storage/expert-residency effects. Unsupported fields remain `unavailable`.
- A conservative critical-path and recoverable-time analysis ending in an
  evidence-based C31 recommendation.
- Investigate and develop feasible Metal operations and multi-row support for
  prefill and verify, then qualify them independently.
- Observe concurrent Bionic/Gemma assistance at system level without modifying it,
  comparing uncontended and concurrent workloads.

### Explicit non-goals

- No presumption that Metal is faster, that poor orchestration caused previous
  negative Metal results, or that every independent calculation should overlap.
- No observation of individual physical GPU threads, exact GPU-core residency,
  or arbitrary hardware counters unless the device exposes and validates them.
- No permanent CPU/GPU placement policy, interrupting in-flight work, violating layer,
  recurrence, summation, KV, or speculative-state dependencies, or forcing GPU
  synchronization merely to make a trace prettier.
- No prompt text, completion text, tool arguments, credentials, keys, model
  paths, or raw user content in trace data.

### Questions C30e must answer per representative workload

1. What is the critical path, which tasks were actually ready, and why did each
   non-running resource wait?
2. Which time is CPU scheduled time, elapsed work interval, queue delay,
   dependency/barrier wait, stall, resource contention, idle, or unknown?
3. Does a supported Metal dispatch execute for the relevant shape, and does it
   shorten end-to-end critical-path time once encoding, queueing, synchronization,
   memory pressure, and CPU feed costs are included?
4. What time is safely recoverable under the current dependency/resource graph,
   with lower/upper bounds and uncertainty? Capacity-body alone is not an answer.

## 2. Provenance and current baseline (do not rewrite it)

### Frozen C30d identities and evidence

| item | authoritative value/location | handling |
|---|---|---|
| C30d checkpoint | `8ac2b3c5125ecf236208904258ba9d7f5e9dd2b7` | preserve |
| production binary | `c/qwen36`, baseline SHA-256 `be461e0d…` | never overwrite |
| C30d side binary | `c/qwen36.c30d`, r2 SHA-256 `f98b16a1…` | preserve |
| qualified evidence | `researchLogs/logs/c30d-runtime-r2-20261202/` | authoritative r2 |
| historical correction record | `researchLogs/logs/c30d-runtime-20261202/` | r1 only; retain |
| raw baseline/r1/r2 artifacts | `researchLogs/logs/c30d-baseline-20261201T065800Z/`, `.../c30d-runtime-20261202/`, `.../c30d-runtime-r2-20261202/` | do not mutate |

`docs/experiments/C30D_BASELINE_AND_QUALIFICATION.md:18-30,64-73,132-190`
records the frozen baseline, side-binary separation, 19 regions, 42 offline
checks, r2 57-check runtime pass, and six identical OFF/ON outputs. C30e must
copy identity metadata into each future run manifest and reject accidental use
of another binary/source schema.

### What C30d establishes—and what it does not

C30d cleanly splits prompt prefill, ordinary decode, and speculative verify;
accounts 19 regions; treats parent envelopes and child subsets as mutually
exclusive in top-level sums; and records aggregate worker body/team/capacity.
It correctly avoids inventing Accelerate worker identities for
`pre_attn_sgemm` (`C30D_BASELINE_AND_QUALIFICATION.md:100-129`). Its r2 six
short qualification probes are correctness/telemetry evidence, **not** a
representative long-agent performance sample.

Useful context—not proof of idle/reusable time—includes a 13,756-token observed
turn where attention recorded 66.1% worker body/capacity, verify attention
78.4%, MoE gate/up 56.9%, down 66.1%, and DeltaNet recurrence 42.8%. Aggregate
body is neither a worker identity nor an occupancy signal. Elapsed body intervals
may include memory stalls and OS descheduling; separate barriers, framework pools,
dependencies and overlapping regions can remain unattributed. Long-context attention rises roughly linearly per generated
token in the earlier real-agent history; C30e must re-measure it rather than
extrapolate a scheduling win.

The source catalogue is the legality boundary: layer output chains; KV and
DeltaNet recurrence/rings; routed-expert gate→up/down→ordered accumulation;
sampling/speculative settle/rollback; and admission constraints remain serial
where documented. See `C30D_TASK_CATALOGUE_SUMMARY.md:31-66` and the full
70-entry `C30D_INDEPENDENT_TASK_CATALOGUE.md`. A forward can be width 1..6
rows, not simply one token; speculative verification must remain separate
(`C30C_TASK_DEPENDENCY_MAP.md:23-95`).

### Hardware scope and topology to record, not assume

The target is Apple M4 with 4 performance plus 6 efficiency CPU cores, six
configured OpenMP workers, 10 GPU cores, and 16 GB unified memory. Record this
as a run-time observed configuration with OS/device build, process affinity/QoS,
thermal and memory-pressure availability. Logical OMP worker IDs and OS thread
IDs are observable candidates; physical P/E core residency and individual GPU
core/thread residency require profiler/counter support and otherwise remain
inferred/unavailable. Never label logical worker 0 as a physical P/E core.

## 3. Metal reality check: dispatch surface, prior lessons, and capability rules

### Static source map for the current IQ2_XXS path

| fact | verified source | C30e implication |
|---|---|---|
| Native path is opt-in and safely falls back | `c/qwen36.c:142-159` | record requested/enabled/init-failed separately |
| IQ2_XXS Metal dispatch requires `t==GQ_IQ2_XXS`, `S==1`, initialized backend and integer-compatible width | `c/qwen36.c:2521-2529`; `ggml_quants.h:89,113` | prompt/verify `S>1` will not use this native GEMV through this call; do not claim otherwise |
| `matmul_d` tries Metal and records CPU fallback for IQ2_XXS | `c/qwen36.c:2553-2568` | trace attempt, eligibility failure reason, success/fallback outcome |
| Decode MoE gate/up and down can try native Metal | `c/qwen36.c:6539-6603`; `6639-6728` | candidate dispatches are serial calls today; trace dependencies and CPU consumption |
| backend exposes synchronous IQ2 profile timing including GPU execution | `c/backend_metal.h:77-98` | preserve no-hidden-sync semantics; route detailed profiling only by tier |
| backend states unified zero-copy, but that does not mean zero contention | `c/backend_metal.h:13-17,190-199` | measure pressure/contention only with supported evidence |

The current C30d scheduler/observer has no combined GPU task trace. The prior
Metal experiments are therefore **inconclusive for this architecture**, not a
verdict on the proposed orchestration. Their reports concern GLM-5.2 on M5 Max
and M1 Ultra, not this M4 IQ2_XXS workload: M5 found an active OMP-spin/thermal
interaction and CPU feed gaps; M1 Ultra found SSD-bound serial decode. See
`docs/METAL-M5MAX-PERF-REPORT.md:1-55` and
`docs/METAL-M1ULTRA-FMT2-REPORT.md:1-96`. Carry these as hypotheses and
instrumentation requirements, never as predicted C30e outcomes.

### Prerequisite: capability investigation and development

Before full-scale surveillance, produce an operation-by-shape matrix for attention,
MoE and DeltaNet in prefill, ordinary decode and speculative verify. For every
operation record weight format, dimensions, row count, device implementation,
dispatch guards, fallback reason and evidence. Distinguish inherent dependencies
and hardware limits from implementation restrictions and existing backend
capabilities. Confirm multi-row restrictions through source inspection and
appropriate qualification tests, including positive and negative dispatch cases.

Develop feasible missing Metal support for relevant multi-row work, especially
prefill and verify, with only the basic dispatch and correctness instrumentation
needed to qualify it. Preserve quantization semantics, mathematical and state
contracts, CPU fallback and existing CPU-only and Metal baselines. Independently
qualify actual GPU dispatch, numerical correctness, memory requirements,
execution cost and runtime stability. Record unsupported operations, unavailable
work, CPU fallback, dependency waits and inefficient allocation separately; explain
when an implementation would require disproportionate effort. If meaningful GPU
participation remains infeasible, report the limitation and review scope before
investing in intensive GPU surveillance. Temporary experimental CPU/GPU placement
is permitted within capability development and qualification, subject to future
execution authorization. Permanent placement policies and scheduler redesign
belong to C31. No scheduler redesign, dynamic worker
allocation, permanent placement policy or production adoption is authorized.

### E0 evidence and the current E1 decision boundary

Read the E0 report as the source inventory: [executive findings and static
limits](C30E_E0_CAPABILITY_MATRIX_AND_IMPLEMENTATION_MAP.md#0-executive-summary-what-the-review-must-decide),
[tensor-format/registration evidence](C30E_E0_CAPABILITY_MATRIX_AND_IMPLEMENTATION_MAP.md#14-routed-expert-tensor-formats),
and [E0 findings](C30E_E0_CAPABILITY_MATRIX_AND_IMPLEMENTATION_MAP.md#91-findings-all-v-unless-marked).
Its original evidence is static, not an E1 runtime result. In short: the frozen
production and C30d binaries are `METAL=0`; default zero-copy expert `mmap`
views were unregistered; only IQ2 gate/up on layers 0–38 are candidates; down
is IQ3/IQ4/Q3 and native IQ2 was `S=1`; fallback can be silent. These facts
bound E1 but do not prove the repaired candidate works at runtime.

**Master decision, superseding E0's proposed negative-cost stop rule:** a
negative GPU performance result starts a bounded diagnostic; it does not by
itself end surveillance. Safety, correctness, or stability failure stops E1
qualification. D1–D4 are the initial, narrow scope: page-aligned bounded
zero-copy views respecting `maxBufferLength`, lifetime/coverage correctness,
and batching only already-ready gate/up experts—no scheduler. D5 (IQ3 down) is
conditional on a separate review: it is neither permanently excluded nor
authorized now. Existing kernel tolerances do not authorize full-model
divergence.

### Metal API availability and graceful degradation

Static host inspection found the Command Line Tools SDK at
`/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`; its headers declare
`MTLCommandBuffer` status and `GPUStartTime`/`GPUEndTime`, `MTLDevice.counterSets`,
counter sample buffers, and `sampleTimestamps:gpuTimestamp:`. This proves SDK
declarations only—not that the current device, OS permission, command boundary,
or counter set is available at runtime.

| tier | request only when available | required behavior if unavailable |
|---|---|---|
| command lifecycle | encode/commit host monotonic times; scheduled/completed handler; command-buffer GPU start/end after completion in host-time seconds relative to system Mach time | validate host origin conversion and uncertainty before comparing to application events; emit lifecycle with `gpu_time_valid=false` if invalid; no `waitUntilCompleted` added solely for tracing |
| raw GPU-counter timestamp correlation | `MTLDevice sampleTimestamps:gpuTimestamp:` before/after scoped capture and calibration uncertainty, **only for raw device-clock samples** | keep uncalibrated device counter times distinct; report no cross-clock overlap claim |
| counter samples | enumerate `counterSets`; check sampling point; create/resolve `MTLCounterSampleBuffer`; accept only validated timestamp/statistic/stage-utilization fields | record set/counter/point/error as unsupported/unavailable, not zero |
| Instruments | Metal System Trace plus CPU Thread State/System Trace; signposts through `os_signpost`; use installed `xctrace` templates only after inventory | retain application trace; no profiler-only required field |

Apple specifies that `GPUStartTime`/`GPUEndTime` are host-time seconds relative
to system Mach time, remain zero until completion, and are read in a completion
handler or after the existing wait; never add a forced wait solely for tracing
([GPU start time](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime)).
`counterSets` is device-specific ([counter sets](https://developer.apple.com/documentation/metal/mtldevice/countersets)); counter sampling must enumerate support and
sampling points first ([sampling GPU data](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers?language=objc)). Paired
**Raw GPU-counter**/CPU timestamps require paired calibration and should be
sampled sparingly because they can affect runtime
([clock correlation](https://developer.apple.com/documentation/metal/converting-gpu-timestamps-into-cpu-time?changes=_1_1)).
Command-buffer host-time values do **not** require raw device-clock
calibration; converting them to the chosen application host clock still
requires verified origin, units, precision and an error bound. See the
[consolidated clock rule](C30E_PREINSTALLATION_OBSERVER_CONTRACT.md#3-clock-domain-correction-and-numerical-validity).

Do not promise hardware occupancy, bandwidth, page fault or thermal values from
Metal counters. Counter samples can be invalid; record validity, OS/device/counter
name and sampling boundary. Native profiler evidence may show scheduling and
threads at a coarser granularity than the app trace; reconcile, do not merge
uncritically.

## 4. Trace contract

### Identity and privacy

Every event contains: `schema_version`, `run_id`, stable pseudonymous
`request_id` (random per run, not derived from prompt/session), `forward_id`,
`token_or_row`, `layer`, `phase` (`prefill|decode|verify|maintenance`),
`task_id`, `parent_task_id`, `dependency_ids`, `source_symbol`, `clock_domain`,
`t_ns`, `validity_flags`, and `drop_epoch`. Do not emit prompt/completion/tool
data, request bodies, environment dumps, keys, or absolute model names.

Task IDs are deterministic only within a trace: e.g.
`r:4/f:17/l:12/t:moe.gu:expert:39:row:0`; external export hashes any potentially
identifying tags. The request mapping exists only in memory for the run and is
destroyed at finalization unless a separately authorized retention rule exists.

### Event families and minimum fields

| family | mandatory fields | meaning |
|---|---|---|
| `task` | `state`, work units/range/shape, logical worker, OS tid, begin/end | states: `created`, `ready`, `assigned`, `begin`, `end`, `completed`, `cancelled` |
| `edge` | predecessor/successor, edge type, observed/unobserved | dependency, barrier, buffer/state, resource or policy edge |
| `cpu` | OMP team/worker, OS tid, `scheduled_in/out` when obtainable, block reason | distinguish elapsed interval from scheduled CPU time |
| `sync` | barrier/lock/resource, `blocked`, `unblock`, owner if known | `barrier_wait`, `scheduler_delay`, `dependency_blocked`, `resource_constrained`, `unknown` |
| `gpu` | device/queue/command/encoder/dispatch IDs, pipeline label/hash, grid/threadgroup, host encode/commit/scheduled/completed/consume times | explicit nesting and asynchronous lifecycle |
| `resource` | VM/pressure/page/thermal/counter name/value/unit/source/validity | source-scoped; no synthetic bandwidth or occupancy |
| `observer` | tier, buffer writes/drops, duration, bytes, clock calibration, overhead sample | makes evidence quality auditable |

For every task record both `elapsed_ns` and, when available, `scheduled_cpu_ns`.
Classify residual interval as `running`, `runnable_not_scheduled`,
`dependency_wait`, `barrier_wait`, `resource_wait`, `external_pool`, or `unknown`.
Never subtract children from parents unless an explicit exclusive accounting field
says so. Existing C30d parents/subsets remain separately linked; top-level phase
sums use envelopes only.

### Example (illustrative schema, not measured output)

```json
{"e":"task","request":"r7","forward":42,"layer":18,"phase":"decode","task":"moe.gu/e39","parent":"moe.whole","state":"ready","work":{"rows":512,"I":512,"S":1},"deps":["route/18"],"t_ns":8123000,"valid":["logical"]}
{"e":"gpu","task":"moe.gu/e39","queue":"q0","command":"cb91","encoder":"ce91","dispatch":"d1","pipeline":"iq2_xxs_gemv","grid":[512,1,1],"threadgroup":[32,1,1],"state":"committed","t_ns":8129000}
{"e":"gpu","command":"cb91","state":"completed","gpu_start_ns":8138000,"gpu_end_ns":8154000,"gpu_time_valid":true,"clock_error_ns":9000}
{"e":"task","task":"moe.down/e39","state":"ready","cause":"gpu_result_available","t_ns":8159000}
```

This demonstrates causality and uncertainty; it does not identify individual
physical GPU threads, prove core occupancy, or make a throughput claim.

### Timeline and correlation model

```
host task ready → CPU assign/encode → commit ────────► completion handler → CPU consume
                              │                           GPU queue/device interval
                              └─ host work may overlap ──────────────────────────┘
```

Use one monotonic host clock for application events. A command-buffer
`GPUStartTime`/`GPUEndTime` interval is Mach-relative **host time**: place it
on the application line only after verifying host-clock origin conversion
and its error bound, not after calibrating raw GPU-device ticks. Raw
GPU-counter intervals need separate paired CPU/GPU calibration.
Encode/commit/scheduled/device-start/device-end/completed/host-consumed are
separate ranges; do not call their union
"kernel time." Multiple encoders/dispatches nest under a command buffer; each
task links to its producer/consumer edge. Clock drift, absent timestamps,
dropped events and external pools contribute explicitly to `unknown_time`.

## 5. Observer architecture and overhead controls

### Three opt-in tiers

1. **Passive baseline:** retain current JSONL and low-rate process/host samples
   from `c/tools/serve_observer.py:1-40,282-363`; add only run identity and
   availability diagnostics. It remains external/passive and has no per-worker
   or GPU causality guarantee.
2. **Scoped detailed CPU+Metal:** enabled for a bounded request/phase/layer/
   task filter. Thread-local fixed-size ring buffers emit lifecycle events,
   logical OMP worker/OS tid, task ranges and Metal lifecycle callbacks.
3. **Hardware diagnostic:** a separately bounded mode for available counter
   sample buffers, signposts and/or Instruments capture. It is never required
   for normal serving and emits availability/failure records.

Compare equivalent observer-off, lightweight continuous, and intensive combined
CPU+Metal runs. Intensive surveillance may slow execution if its overhead is
measured and bounded and the evidence remains valid; document perturbation and
do not introduce synchronization solely for visibility.

Implement producer rings per CPU thread and a bounded GPU-completion queue.
Use thread-local writes, sequence numbers, drop markers, per-run byte/event
budgets, asynchronous draining, and a single collector/serializer. Never put
an atomic, allocation, lock, sysctl, counter read or file write in an inner
row/kernel loop. Sampling points must be phase/task boundaries; sample GPU/CPU
clock calibration infrequently. Measure observer-on/off overhead, trace size,
drops, latency perturbation, completeness, and overhead confidence intervals.

Every trace declares: requested tier; active capabilities; sampling rate;
buffer capacity; event/drop counts by producer; missing sequences; clock error;
untraced external time; and whether a task graph is complete enough for
critical-path analysis. A trace with missing mandatory dependency/lifecycle data
can still be descriptive but cannot make a recoverable-time claim.

## 6. Analysis method: from CCTV to defensible recommendations

1. Build a DAG from observed task events plus static legality edges. Mark an
   edge observed, inferred from source, or unknown. Preserve sequential layer,
   recurrence, ordered sum, KV, and speculative rollback edges.
2. For each worker/task, compare normalized work units (rows, bytes, dimensions,
   expert pairs, kernel grid/threadgroups) with elapsed, scheduled CPU, GPU
   execution and wait rates. Do not compare raw durations of unlike shapes.
3. Reconstruct the critical path using completed intervals and valid causal
   edges. Attribute off-path ready intervals separately: ready but not assigned,
   CPU-limited, GPU queue-limited, memory/page/thermal limited, or unknown.
4. Compute conservative recoverability. A theoretical opportunity is a
   hypothesis until supported by sufficiently reliable evidence, and an
   estimated opportunity is distinct from an experimentally demonstrated gain.
   A conservative lower estimate requires a measured non-critical ready task,
   evidence of no conflicting resource/dependency, and measured reassignment and
   synchronization overhead; otherwise the lower bound is zero or unknown.
   **Upper bound:** a
   counterfactual critical-path schedule constrained by all known edges and
   resource capacities. Report `unknown` rather than treat capacity-body or
   queue gap as reusable. Include observer and calibration uncertainty.
5. Rank candidates by reproducible critical-path reduction potential, evidence
   quality, correctness risk, memory/thermal cost, and implementation cost.
   Candidate ideas—six CPU workers on ready attention while a GPU handles a
   supported MoE/DeltaNet projection/subpart—are hypotheses only. Placement is
   chosen from actual readiness/shape/resource cost, not hard-coded.

The production analogy is a policy test, not a scheduler mandate: if four ready
workers serve an urgent output-critical task and two handle a ready enhancement,
reassign only after task completion; never interrupt in-flight work. Favor
response serving over background tasks when evidence and policy say so. A layer
or token cannot overlap merely because a CPU core looks unused, and unassigned
capacity is not automatically reusable.

## 7. Implementation sequence and qualification gates

### Phase E0 — Metal capability investigation (stop for review)

- Map event insertion points to symbols and line ranges, preserving C30d's
  19-region accounting. At minimum inspect `matmul_d`, `moe_gq_run`,
  `moe_gq_decode`, `attention`, `deltanet`, `gq_matmul_act`,
  `gq_matmul2_act`, and Metal queue/encoder helpers.
- Inventory build guards, enabled fallback reasons, IQ2_XXS shapes and actual
  Metal call sites; enumerate SDK declarations versus runtime device capability.
- Design the trace ID/clock/overflow/privacy contract and an offline validator.
- Deliver an implementation map and capability matrix. Do not compile or run.

### Phase E1 — Metal capability development and independent qualification

**Resume here: safety blocker.** Terra reports a repaired copied-weight GEMM
offset and 77 passing row comparisons; null/identical/partial-overlap multi
outputs are rejected, distinct registered matrices and a partially unresolved
list regression pass. These are reports, not independently checked runtime
qualification. The repaired candidate is not promoted. `c/qwen36` and qualified
`c/qwen36.c30d` remain frozen; the side `c/qwen36.c30e` is older/unqualified.

Before any capability-performance decision, resolve the lifetime race found by
independent read-only review. In the current implementation, `resolve` drops
`g_slab_mtx` before encode/commit, while unregister removes a slab then waits
idle; a caller can still commit work that reads caller-owned `mmap` memory.
Retaining an `MTLBuffer` does not retain the host mapping. This audit applies to
older attention/GEMM and async MoE as well as IQ2. Queue-idle shutdown and an
async handle being returned do not establish that the handle is finished. An
incomplete lease candidate now exists; see the handover progress below.

Implement only the reviewed D1–D4 scope and minimal dispatch/correctness
evidence after this blocker is closed: bounded page-aligned zero-copy views,
device `maxBufferLength`, complete mapping coverage/lifetime, and batching of
already-ready gate/up experts. Do not add a scheduler. IQ3 down is D5 and needs
separate approval. Independently verify eligible/ineligible shapes, fallback,
numerical and model-state correctness, actual GPU dispatch/completion, memory,
cost and stability. 64/65/128-row cases, partial registration cleanup, model
mapping destruction, CPU-off/on logit divergence with zero reported GPU calls,
KV/DeltaNet state, and speculative rollback remain open. A pass in one phase
    does not qualify another. Isolated E1 builds, tests and qualification
    experiments are authorized; production service changes are not.

#### E1 retained evidence and provenance

- Device `maxBufferLength` was reported as 9,534,832,640 bytes, below the
  11,819,399,456-byte shard. Bounded, 16 KiB-aligned gate/up registrations
  supersede the whole-shard language in the earlier E0 proposal. A prior run
  reported 78 registrations covering approximately 5.03 GiB; this is not a
  lifetime qualification.
- The isolated test logs `c/.c30e-build/iq2_test_repair.out` and
  `c/.c30e-build/iq2_review_test.out` record the reported copied-buffer and
  multi-dispatch tests respectively. They predate the required lifetime repair
  and do not establish a safety pass. The candidate and old side binary lack a
  source-linked build manifest.
- Prior exploratory logits in the temporary `c30e-run` directory differed even
  between runs reporting zero expert GPU dispatches. Expert counters are
  aggregate and do not rule out other GPU activity. The cause remains unknown;
  do not attribute the difference to Metal without controlled evidence.
- Preserve kernel gates `max_norm <= 1e-5` against the integer reference,
  `<= 1e-2` against the f32 reference except for the specifically approved
  deterministic 256x1 fixture below, and byte-identical batch-one output.
  Keep `Q36_EXP_I8=1` off during IQ2 qualification.

#### E1 safety contract: registration lifetime and dispatch

This is a required design/implementation contract, not a claim about the
current backend.

- **Ownership and states.** A registration identifies its exact owner/mapping,
  host range, generation and backing `MTLBuffer`; it is `active`, `retiring`,
  then `drained`. Its owner/mapping remains alive through every lease. Define
  duplicate, replacement and overlapping-range semantics from actual callers;
  draining one registration cannot imply another alias of the same owner is
  safe to free. Replacement/re-registration must not invalidate old users.
- **Acquire/resolve.** While the registry lock is held, resolve must validate
  the complete requested range against one active registration and acquire its
  per-registration lease atomically. It returns an identity/generation-bound
  lease, not merely an ARC-retained `MTLBuffer`. Multi-resolve either acquires
  all leases or unwinds every acquired lease before CPU fallback.
- **Release/completion.** A synchronous lease covers encode, commit and actual
  GPU completion, then releases by RAII/one cleanup path. Async work transfers
  a completion-owned lease; completion, fault, abandonment and pre-submit
  failure release exactly once. After commit it cannot release before the
  command reaches a completion/fault terminal. No host free/unmap may occur
  until every referencing lease drains.
- **Retirement/shutdown.** Unregister first linearizes `retiring` (so new
  acquisitions fail), then waits outside the global registry lock only for that
  registration's leases before releasing its backing buffer; successful return
  is the owner's permission to free. Shutdown/replacement block new resolves,
  account for relevant in-flight and pre-submit work plus shared
  device/queue/pipeline lifetime, and prevent shutdown/reinit races.
- **Concurrency discipline.** Derive lock order from the implemented paths,
  documenting interactions with `g_slab_mtx`, `g_iq2_mtx` and other locks.
  Never wait while holding the global registry lock, block a completion path,
  or introduce unnecessary global serialization or lock inversion.

Audit every resolve caller and every owner free/unmap/failure unwind, including
old synchronous attention/GEMM and async MoE—not IQ2 alone. Record which
requirements are implemented versus still design requirements.

#### E1 deterministic gate and deliverables

Use controlled barriers/hooks, never sleeps or a crash as evidence. Required
tests include: acquire/resolve then pause before encode/commit; concurrent
unregister must not return; resume, complete, then unregister returns and safe
unmap follows. Also prove retiring rejects new leases; unrelated registration B
continues; pending async handle, abandonment and completion; shutdown races;
replacement/duplicate/overlap and mapping destruction; partial multi-resolve;
injected failures before/after submission; exactly-once release; no deadlock;
and bounded timeouts/negative cases. Deliver the caller/owner audit, lock-order
evidence, deterministic test results, and a coverage map. Only then may E1
claim the safety gate passed. No runtime claim exists until those tests run.

#### E1 lease-handover progress (2026-12-03; not independent qualification)

- Candidate implementation: `c/backend_metal.mm` now gives each registered
  range an immutable generation/owner, `active -> retiring -> drained` state,
  and a counted lease acquired while `g_slab_mtx` is held. Exact duplicate
  registrations are idempotent; replacement and any overlap are refused. An
  unregister removes/retire-linearizes under the registry lock, then waits for
  that owner's leases without the registry lock before residency removal and
  caller free permission. Shutdown applies the same retirement/drain rule.
  The order is registry -> owner only; completion releases only the owner lock.
- Coverage wired in this candidate: registered IQ2 GEMV/GEMM/multi, the older
  registered attention/layer/GEMM resolve sites, and sync plus asynchronous
  MoE submission all collect leases; a submitted command buffer owns release
  through its completion handler. Pre-submit and partial-resolve failure unwind
  by scope destruction. This is implementation coverage, not proof that every
  caller's CPU fallback mapping remains externally owned.
- Controlled test: `c/tests/test_iq2_xxs_metal.c` has a one-shot barrier after
  A resolves/acquires and before commit. It observed unregister A retire and
  remain blocked, rejected a new A resolve, completed unrelated B, then resumed
  A and observed safe A retirement. It also checks exact duplicate acceptance
  and aligned partial-overlap refusal. Correction: the isolated binary exits 1;
  the earlier handover incorrectly reported 0 because its tool wrapper did not
  display the process exit code. A repeat explicitly captured exit 1; see
  `c/.c30e-build/lease-test.out`. The same run printed two pre-existing-looking
  f32-reference tolerance mismatches for the 256x1 row (`0.01192225 > 0.01`),
  so it is not a clean kernel/correctness qualification.
- Provenance: source `HEAD` was
  `7d544c113bc1c01c95ca2ed36f3f6650b44dce32`; source SHA-256 after this
  candidate: `backend_metal.h f406b43d…`, `backend_metal.mm b72d0f80…`,
  `qwen36.c 609446db…`, `test_iq2_xxs_metal.c 2abb454b…`. The isolated build
  used `clang++ -x objective-c++ -std=gnu++17 -fobjc-arc -O3` and wrote only
  `c/.c30e-build/backend_metal.lease.o` and
  `c/.c30e-build/iq2_xxs_metal_lease_test` plus logs. Frozen `c/qwen36` and
  `c/qwen36.c30d` remained the required `be461e0d…` and `f98b16a1…` hashes.
- **Resume point:** independently review this candidate's lock/lifetime and
  add deterministic async pending/abandon/fault, shutdown/reinit, partial
  registration/unwind, exact-once completion, and CPU-fallback owner-lifetime
  tests before claiming the E1 safety gate. Do not begin E2.

- Identical-input numerical comparison: compiled the same test source with
  `C30E_NUMERIC_ONLY`, advancing the same deterministic RNG fixture, against
  the preserved pre-lease `backend_metal.review.o` (SHA-256
  `7fc8706fb051865f056a5d65ae781b5b71ca274b64905648055ce29bc506f17b`)
  and `backend_metal.lease.o` (`558ce2ba61b463a0456a834e3753f74034458d11c51f42e5160787bbbae01997`). Both
  exited 1 and produced the identical registered and copied f32 `max_norm`
  `0.01192225` on 256x1. Logs: `c/.c30e-build/numeric_prelease.out` and
  `numeric_lease.out`. This mismatch predates the lease object; the 0.01 gate
  remains unchanged. The objects are preserved prior artifacts, not reconstructed
  from source-linked manifests.
- Further review identified unresolved candidate races: unregister erases a
  retiring registration before draining, allowing a concurrent registration of
  the same range and a second unregister to return before the first drain;
  registration publishes before residency-set addition; shutdown/reinit and
  callers' CPU fallback are not coordinated. The candidate must not be used as
  a safety-qualified backend. Next implement shared owner lifetime spanning CPU
  fallback, retirement tombstones and synchronized registration/shutdown, then
  execute the lifecycle matrix above. No such repair or tests are claimed here.

#### E1 registry follow-up (2026-12-03; safety gate remains blocked)

- Inspected the uncommitted candidate before changes. A partial registry repair
  in `c/backend_metal.mm` retains a retiring tombstone while unregister drains,
  rejects overlapping or duplicate registration during retirement, and makes a
  concurrent unregister that finds the tombstone wait for its drain. Residency
  addition now precedes publication, under registry -> residency lock order.
  This adds a Metal call under the registry lock; its performance cost is unknown.
- The existing controlled IQ2 race fixture now also attempts exact
  re-registration while A is retiring. The isolated build
  `c/.c30e-build/iq2_registry_test` reported `registration lifetime ok`, but
  exited **1**: registered and copied 256x1 f32 comparisons both remain
  `max_norm=0.01192225`, above the unchanged 0.01 gate. See
  `c/.c30e-build/iq2_registry_test.out` and `.err`. This is not a full
  regression or a safety qualification; the concurrent-unregister path has
  not yet been independently exercised.
- Build provenance: `clang++ -x objective-c++ -std=gnu++17 -fobjc-arc -O3 -c
  backend_metal.mm` produced `backend_metal.registry.o` (SHA-256
  `7941cefc61735c29793dcc325efdfab4bc3d699d51f4dfa037909484f4bec2aa`);
  `clang -O3 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -c`
  compiled the test, linked with Metal, Foundation, Accelerate and libomp.
  Source hashes: backend
  `e40ad5c46a042d09ae4fbfb2078f485fb474f8951f5de30457583fdaef44ed2d`,
  test `b9360f21f438503d31a9aa2c4a18eda96d9bf074a32abbcb390dd51deb8026ab`.
  Binary hashes for the frozen `c/qwen36` and `c/qwen36.c30d` remain
  `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`
  and `f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`.
- **Important remaining hazard:** shutdown still clears the registry and can
  race the new tombstone/drainer, including a second unregister waiter; the
  partial repair must not be used as a production or qualified backend.
  Registration versus shutdown/reinit and CPU fallback ownership are also
  unresolved. Owner-side coordination is still needed after unregister returns:
  a registry tombstone cannot protect against re-registration after removal
  while a caller independently frees the same address. Next reconcile shutdown
  and owner lifecycle with the tombstone protocol, then add controlled tests for
  both unregister waiters and shutdown/reinit before any safety claim. Diagnose
  the numerical failure without relaxing the tolerance. All other required
  lifecycle and model-state coverage above remains open; E2 has not begun.

#### E1 lifecycle follow-up (2026-12-03; partial candidate)

- Shutdown now closes the registry before draining and uses the normal
  unregister/join path rather than independently clearing tombstones.
  Init, shutdown and registration are serialized by a lifecycle mutex; registry
  resolve checks the closed flag. The new ordering is lifecycle -> registry ->
  owner or residency, while completion takes only the owner lock. This does
  **not** establish backend-wide shutdown safety: dispatches using unregistered
  buffers and dispatch code that continues accessing shared state after GPU
  lease completion are not yet covered. Concurrent register throughput is also
  newly serialized and unmeasured.
- A deterministic second-unregister joiner hook confirms both unregister calls
  remain blocked during the paused lease and return after resumption. The
  isolated `c/.c30e-build/iq2_lifecycle_test` reports registration lifetime
  `ok` and exits **1** on the same two f32 tolerance failures. Build output is
  `c/.c30e-build/lifecycle-build.out`; test output is
  `c/.c30e-build/iq2_lifecycle_test.out` and `.err`. This test does not exercise
  shutdown/reinit or establish bounded join time.
- Next: protect the complete public dispatch lifetime and shared state across
  shutdown/reinit, including copied-weight and post-completion CPU consumption,
  before executing a controlled shutdown race. Add ownership spanning CPU
  fallback, then finish fault/async/owner tests. The previous follow-up's
  shutdown hazard is only partly addressed, not cleared.

- Numerical diagnostic (same deterministic fixture; no gate changed):
  `c/.c30e-build/iq2_diagnostic` exits 1 and shows 256x1 CPU integer versus
  unquantized f32 `max_norm=0.01192187`; both registered and copied GPU results
  versus CPU integer are `3.791271e-7`, while both versus f32 are
  `0.01192225`. See `.c30e-build/iq2_diagnostic.out` and `.err`. The integer
  path uses quantized activations and the f32 reference does not. On this fixture
  the specified integer and f32 limits are mutually incompatible: even an
  integer-reference match within `1e-5` cannot close the approximately
  `0.00192` excess over the f32 limit. This explains the failure but does not
  waive it or establish full-model correctness. A change to the fixture, numeric
  reference, or acceptance contract requires review/authorization; do not
  silently remove the case or weaken the limits. Independent of that decision,
  the backend-wide lifetime and state requirements remain open.

#### Approved numerical distinction (2026-12-03)

The user approved distinguishing inherent activation-quantization error from
Metal implementation error. The original deterministic 256x1 fixture and f32
reference remain, including its measured discrepancy above. The exception is
fixture-specific, not a general f32 tolerance relaxation: the CPU integer
baseline must remain in `[0.01191, 0.01193]` normalized to the same f32
reference, and GPU-versus-f32 must not exceed that baseline by more than
`1e-5` in that same normalization. The independent Metal-versus-integer
`1e-5` gate and byte-identical batch-one gate remain mandatory; all other f32
cases retain `0.01`. This decision does not waive unexplained full-model
divergence or KV, DeltaNet, speculative rollback, memory-safety or lifecycle
requirements. Identical-input verification and subsequent safety tests must be
recorded below before any qualification claim.

#### IQ2 numerical and shutdown progress (2026-12-03; still not E1 safety qualified)

- Local checkpoint `2827a5de` preserves the partial E1 implementation, focused
  regression test, this master and the E0 supporting document. It is explicitly
  **not safety-qualified**. Generated artifacts, raw logs and unrelated files
  were excluded; no remote push or history rewrite was performed. Subsequent
  work is tracked below and is not implied to be in that checkpoint.
- The retained fixture computes CPU-integer-versus-f32 and GPU-versus-f32
  against the same deterministic f32 value and denominator; all original
  measurements are printed. `c/.c30e-build/iq2_guard_test` exits 0 under a
  90-second subprocess timeout: 256x1 integer/f32 `0.01192187`, registered
  and copied GPU/f32 `0.01192225`, and GPU/integer `3.791271e-7`. Other f32
  comparisons retain `0.01`, integer comparisons `1e-5`, and batch-one checks
  remain unchanged. Full output and errors:
  `c/.c30e-build/iq2_guard_test.out` and `.err`. This is focused test evidence,
  not full-model or independent E1 qualification.
- IQ2 GEMV/profile, GEMM and multi now hold a call guard from public entry
  through host output consumption. Registry shutdown closes admission and waits
  for those calls before draining registrations and tearing down shared state.
  The deterministic `IQ2 shutdown/reinit` fixture pauses a registered dispatch,
  observes shutdown close admission and block, starts reinit, resumes the
  dispatch, and checks shutdown/reinit plus a new dispatch. It reports `ok`.
  It does **not** prove all scheduling interleavings, copied-weight shutdown,
  async MoE, or other public backend operations; those remain unguarded.
- Build: `clang++ -x objective-c++ -std=gnu++17 -fobjc-arc -O3 -c` and the
  previously recorded clang/libomp test link. SHA-256: backend source
  `91342f65874de71111cf70fdfb589e6c4e502a6c3f2eea6d595dfcd7f581f675`,
  header `df4d123e898dd9c12f595dd18dc82a40f265ef3d3b01355dafaebb7a1d3732f5`,
  test `2343cc5543776458284e2313050e539b62e5e4fb11f2e86e0724471ce00dfe6c`,
  backend object `d990302276e0246ef04e41c5cb4a55425235e0ecdd36176288a370ecb937e394`,
  test binary `b5695efa03fb02f36daa3e2cb27586eae2c0b7fc6adb0a9d263d1f515a585ffc`.
  Frozen binary hashes remain the values recorded in the registry follow-up.
- **Next:** extend lifetime/admission protection and audit to every public
  backend operation and async handle, including post-completion host work;
  coordinate owner lifetime across CPU fallback and mapping destruction.
  Exercise shutdown/reinit, pending/abandoned/faulted async, copied weights,
  partial registration/unwind, and failure injection with deterministic bounded
  tests. The current IQ2-only guard is not a backend-wide safety solution.
- Additional boundary fixture: `c/.c30e-build/iq2_boundary_test` exits 0
  within a 90-second subprocess timeout. A registered 256x8 GEMM at batch 64
  compared every row to CPU integer (row 63 `max_norm=8.681803e-8`); GEMM and
  multi at batches 65 and 128 returned refusal without changing an output
  sentinel. The retained 256x1 and IQ2 shutdown/reinit cases also passed.
  Output: `c/.c30e-build/iq2_boundary_test.out` and `.err`. These small-shape
  API tests do not prove prefill/verify model-state correctness or general
  fallback owner lifetime.
- Owner audit found `q36_iq2_gq_alloc` previously recorded a registration
  length even when the void registration wrapper silently refused it. It now
  uses checked registration and records ownership only on success; allocation
  remains available for CPU fallback. `qwen36.c` compiled with `-DCOLI_METAL`
  into isolated `.c30e-build/qwen36.checked-reg.o` (log
  `.c30e-build/qwen36.checked-reg.log`). This fixes status bookkeeping only:
  unregister still does not protect CPU fallback readers and the zero-copy
  mapping's destruction/partial-registration unwind is not yet qualified.

#### Post-checkpoint backend admission progress

- Local milestone `61ba98b6` records the partial guarded-call extension and
  older-GEMM regression below. It is not an E1 safety qualification.

- Final checkpoint `bf478f0b` preserves the complete C30e source, regression
  test suite, master tracker and E0 supporting document. Explicitly **not
  safety-qualified**: all qualification gates from the spec remain open.

  Remaining E1 obligations (per spec §7 and §9):
  * Lifetime and admission protection across every public backend operation
    (attention, layer decode, MoE begin/submit, async handles, GEMM, GEMV,
    multi-dispatch, slot allocation and destruction). Recorded via the
    `BackendCallGuard` mechanism in `c/backend_metal.mm` for IQ2 and selected
    entry points; other operations still unguarded.
  * Async-handle lifetime: pending/abandoned/faulted handles, exactly-once
    release, and shutdown respecting in-flight state.
  * CPU-fallback owner lifetime: mapping destruction, partial-registration
    unwind, and coordination across register/unregister/free unwind cycles.
  * Shutdown/reinit races across all public paths (not just IQ2), with
    deterministic bounded tests.
  * Model-state correctness for prefill, decode and verification paths,
    including speculative rollback where applicable.
  * KV and DeltaNet resource tracking and coverage.
  * Numerical qualification beyond the approved 256x1 fixture exception.
  * Full C30d 19-region envelope compatibility and privacy filtering.

  Passed regression tests (all within 90-second subprocess timeout):
  * `c/.c30e-build/iq2_clean_test`: registration lifetime `ok`, batch bounds
    (65/128 refused), IQ2 shutdown/reinit `ok`, older GEMM shutdown `ok`.
  * Numerical fixture: 256x1 CPU-integer vs f32 `0.01192187`, Metal vs f32
    `0.01192225`, Metal vs integer `3.791271e-7` (approved exception).
  * Small-shape API: GEMV/GEMM/multi at registered shapes; 65/128-row refusal.

  Build provenance (SHA-256):
  * backend source `91342f65874de71111cf70fdfb589e6c4e502a6c3f2eea6d595dfcd7f581f675`,
    header `df4d123e898dd9c12f595dd18dc82a40f265ef3d3b01355dafaebb7a1d3732f5`,
    test source `75b16f625f493e7413f4ad82f7f38d63180e78a0ee17cacc36b5a7a1df40b85b`,
    test binary `bf478f0b` (this checkpoint).
  * Frozen binaries `c/qwen36` (`be461e0d...`) and `c/qwen36.c30d` (`f98b16a1...`)
    unchanged.

  Next: systematically complete the remaining lifecycle matrix tests per
  spec§7, record results, and only then reassess the E1 safety qualification
  gate. No E2 work began; E2 requires independent E1 qualification, review
  and approval.
- Extended the shutdown call guard to the registered attention decode, layer
  decode and older GEMM entry points, synchronous MoE entry points, and the
  submission phase of async MoE begin. Shutdown now waits for these guarded
  public calls as well as IQ2 calls before teardown. This is a partial
  implementation only: other public operations and async-handle completion or
  abandonment are not yet covered, and no new controlled race has been run for
  these added entry points. CPU fallback owner lifetime remains unresolved.
- `c/.c30e-build/backend_metal.guarded.o` compiled successfully; the isolated
  `iq2_guarded_test` exited 0 under a 90-second subprocess timeout, with logs
  in `c/.c30e-build/iq2_guarded_test.out` and `.err`. This confirms no detected
  regression in the existing IQ2 suite, not correctness of the added guards.
  Next add deterministic controlled tests for the newly guarded operations and
  explicitly design async handle ownership/abandonment, then cover the other
  public backend operations and fallback owners.
- Added a controlled older GEMM fixture: after both registered weight and scale
  ranges resolve, pause before submission, start shutdown, observe closed
  admission and blocked shutdown, then resume and check the zero-weight result
  and reinitialization. `c/.c30e-build/iq2_oldgemm_test` exits 0 within a
  90-second process timeout and reports both `old GEMM shutdown ok` and
  `IQ2 shutdown/reinit ok`; logs use that binary's `.out` and `.err` names.
  This does not test attention, layer decode, MoE, or host mapping destruction.
  SHA-256: backend source
  `47e998e1805ac37665e438df61382d78ebcb45d6c1dae3fc6dcddc1d0fc461d1`,
  test source `75b16f625f493e7413f4ad82f7f38d63180e78a0ee17cacc36b5a7a1df40b85b`,
  backend object `f79f2f410dc037b7168b5851e567ef391aa5792d62847f57fba192ecba422bcc`,
  test binary `a7936343278dbe27feaf5ad6038f971cca8740bfa483383a011acc67b58d354e`.

#### E1 exhaustive public-operation coverage matrix (implementation checklist)

**Correction on resume:** The matrix and L1–L4 entries below overstate coverage.
Treat **every row as open or partial**, including rows labelled `done`, until
the required lifetime contract and its corresponding controlled tests have
been verified. In particular, closed-admission refusals do not prove safety of
an already admitted call; a sequential slot register/unregister test does not
prove concurrent slot destruction; and the owner-hold fixture does not exercise
CPU fallback or unmapping. The async handle is freed at either terminal:
subsequent or concurrent terminal calls are invalid, not safely rejected by
its magic field. The five-second spinner wait can expire while the spinner is
still running; it is not a join. Read-only device queries can also race
shutdown, and `wrap()` can use caller-owned zero-copy memory, not just copies.
The L1–L4 reported test outputs are retained as historical observations, not
evidence that these rows or E1 have passed.

**Immediate checklist:** establish owner-side synchronization before pointer
acquisition and across fallback, including failed or unavailable registration;
design async termination and shutdown without use-after-free or indefinite
abandoned-handle waits; synchronize spinner start/stop and teardown; protect
slot/tensor lifetime and status queries; then exercise actual in-flight paths,
faults, partial registration unwind and mapping destruction with bounded,
controlled tests. Numerical/model-state qualification must wait for that
contract; the uncommitted elementwise/KDA microtest is exploratory only.

**Resume spinner candidate:** `spin_start` now participates in admission, and
start/stop are serialized. Shutdown closes admission, drains admitted calls,
then waits for spinner exit without a timeout before device teardown. Thus a
wedged device may block shutdown rather than allow unsafe teardown. The isolated
`c/.c30e-build/iq2_resume` run exited 0 under a 90-second process timeout and
reported `spin stop/shutdown ok`, but that sequential fixture does not prove a
concurrent start/stop/shutdown race. Source SHA-256: backend
`f280761cf57320bcf0c1249ee1c7adf98427c096c00a7888d273c01e39f1f8fd`;
test source `51536c3af2b90e4ca6b176cb95a69544ed88f3fe192e7eae4c7b6ba6a55824d0`
(uncommitted exploratory edits; verify exact hash before reuse); binary
`3b201424597ec87ae27ba5f9784e4ca9781978025e95cff5f5b87b2d62fd8296`.
This is not a lifetime safety pass.

This is the authoritative implementation checklist for the E1 lifetime-safety
contract. Every public `coli_metal_*` entry point declared in
`c/backend_metal.h` is listed. Column meanings:

* **Reg**: does the operation resolve one or more registered slabs and acquire
  leases (`SlabLeaseScope` / multi-resolve), or operate only on its own copied
  buffers?
* **Owner**: what must stay alive for the whole call — a registered host mapping
  (lease until GPU completion) or just caller-owned host arrays copied into
  backend buffers before return.
* **Admission**: is the public call inside `BackendCallGuard` so shutdown closes
  admission and waits for it before tearing down shared device/queue/pipeline
  state?
* **Completion**: synchronous (wait before return, host output consumed before
  return) or asynchronous (handle; completion/abandon/fault terminal).
* **Test**: deterministic regression that closes the row; `done` means it has
  passed and is recorded below, `open` means it must be added.

No row is closed by inspection alone: each requires a passing bounded test.
Rows marked `partial` are implemented but not yet independently qualified.

| # | Public operation | Reg / leases | Owner lifetime | Admission | Completion | Test | Status |
|---|---|---|---|---|---|---|---|
| 1 | `init` / `shutdown` / `available` | registry open flag | device+queue+pipelines | lifecycle mutex; close then drain | sync | shutdown/reinit regression (`iq2_oldgemm_test`, `iq2_l3_test`, lifecycle-only, final normal/ASan) | existing evidence applicable within tested scope |
| 2 | `register_ranges` / `register_checked` / `register` | stages complete batch; publishes only after every range validates and wraps | caller owns mapping; active exact duplicate remains idempotent | lifecycle+registry mutex; refuses when closed | sync | `test_qwen36_metal_owner.c`: second shard fails during map; second interval overlaps a prior registration; verifies zero partial registrations, prior survives, retry publishes both | partial-registration cleanup tested |
| 3 | `unregister` | retires tombstone, drains leases | caller may free only after drain | registry lock linearizes retirement | sync | two-joiner unregister fixture (`run_lifetime_regression`) | shared safety obligation — evidence applicable |
| 4 | `max_buffer_length` / `mem_info` / device and affine availability | none | device/pipeline read while admitted | guarded | sync | `query-close` paused admitted `mem_info` before device read; observed closure and new-query refusals; resumed valid memory read, joined shutdown, reopened | shared safety obligation — evidence applicable; admitted `mem_info` interleaving only |
| 4a | `stats` | none | live tensor and slot accounting | synchronization with publication/destruction required | sync snapshot | F3 `check_metadata` (exact current backend, unchanged test); F1/F2 raw slabs report zero tensor charge | qualified reachable — coherent pairs, generation-safe |
| 5 | `tensor_free` / `tensor_bytes` | wrap cache | tensor buffer | teardown-admission gate plus active-call drain | sync | copied-weight teardown and stress fixtures | off-profile exclusion/refusal — shared API protocol applies |
| 6 | `slot_register` / `slot_unregister` | slot buffer registry | slot host mapping | teardown-admission gate plus active-call drain | sync | slot lifecycle and concurrent stress fixtures (`iq2_l3_test`, final suite) | off-profile operation with applicable shared safety requirements satisfied — refill concurrency untested; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch |
| 7 | `iq2_xxs_gemv(_profile)` | one weight slab lease | registered mapping through completion | guarded | sync + host consume | registration lifetime + numeric fixture (P2, F1/F2, O1) | qualified reachable — driver Error untested |
| 8 | `iq2_xxs_gemm` | one weight slab lease | registered mapping through completion | guarded | sync + host consume | 65/128 batch + boundary fixture (F1/F2, P2, R1) | qualified reachable |
| 9 | `iq2_xxs_multi` | multi-resolve, all-or-unwind | every registered mapping through completion | guarded | sync + host consume | multi-dispatch fixture (gathered D3, F1/F2, P2) | qualified reachable |
| 10 | `gemm` (older sync) | weight+scale slab leases | registered mapping through completion | guarded | sync + host consume | older GEMM shutdown fixture (`iq2_oldgemm_test`, final suite) | off-profile operation with applicable shared safety requirements satisfied |
| 11 | `attn_decode` | attn weight/KV-cache slab leases | registered mapping through completion | guarded | sync + host consume | admission fail-closed (L3); dispatch race fixture still open | off-profile exclusion/refusal (historically partial) |
| 12 | `layer_decode` | many weight+cache slab leases | registered mapping through completion | guarded | sync + host consume | guarded by inspection; dispatch race fixture still open | off-profile exclusion/refusal (historically partial) |
| 13 | `moe_block` | g/u/d+scale slab leases | registered mapping through completion | guarded | sync + host consume + scatter | controlled MoE sync shutdown fixture (L4) | off-profile exclusion/refusal |
| 14 | `moe_block_clamped` | g/u/d+scale slab leases | registered mapping through completion | guarded | sync + host consume + scatter | guarded by inspection; dispatch race fixture still open | off-profile exclusion/refusal (historically partial) |
| 15 | `moe_block_begin` | g/u/d+scale leases transferred to command completion | source through completion; private result and copied row metadata belong to caller's handle; admission transferred to consuming terminal | guarded through submission | async | **Superseded:** `async2` (historical); controlling: `90a06330` final normal/ASan, `5e166d77` relink — shutdown blocks until abandon releases transferred admission; completion owns GPU leases | off-profile operation with applicable shared safety requirements satisfied — ordinary IQ2 is synchronous |
| 16 | `moe_block_end` / `moe_block_abandon` | completion releases GPU leases independently | exactly one terminal per handle; end waits and scatters from retained result; abandon releases transferred admission | private shared teardown lease through terminal | sync end or discard without scatter | async abandon/fault and shutdown/reinit fixtures (final suite, `5e166d77` relink) | off-profile operation with applicable shared safety requirements satisfied — ordinary IQ2 is synchronous |
| 17 | `matmul` | wrap cache (no slab lease) | cached weight buffer | guarded | sync + host consume | backend-wide admission fixture (L1,L3); R1 verifies changed Qwen fallback caller | qualified reachable |
| 18 | `matmul_affine` / `affine_capability` / `affine_available` | wrap cache | cached weight/scale/bias | guarded | sync + host consume | backend-wide admission fixture (L3) | off-profile exclusion/refusal |
| 19 | `matmul_affine_slot` | slot buffer (refill-safe) | slot mapping through dispatch | guarded | sync + host consume | admission fixture (L3); slot lifecycle (L3) | off-profile exclusion/refusal |
| 20 | `rmsnorm` / `add` / `silu_mul(_clamped)` | none (managed copies) | caller host arrays copied before return | guarded | sync + host consume | backend-wide admission fixture (L1,L3) | off-profile exclusion/refusal |
| 21 | `rtop8` | none (host arrays) | caller host arrays | guarded | sync + host consume | backend-wide admission fixture (L1,L3) | off-profile exclusion/refusal |
| 22 | `kv_write` / `kv_clear` | none | no host memory accessed | unconditional refusal, independent of lifecycle | sync return 0; no submit | `test_standalone_kv_refusal`: check return and all source/cache bytes on an open and closed backend | qualified reachable (refusal) — CPU logical KV authoritative |
| 23 | `kda_state` / `kda_conv_silu` / `kda_l2_norm` / `kda_fused_token` | wrap cache for persistent state | persistent state buffers | guarded | sync + host consume | backend-wide admission fixture (L3) | off-profile exclusion/refusal |
| 24 | `train_tmul` / `train_lora_fwd` / `train_lora_bwd` | none (managed copies) | caller arrays copied before return | guarded | sync + host consume | backend-wide admission fixture (L3) | off-profile exclusion/refusal |
| 25 | `spin_start` / `spin_stop` | own queue/buffer | own joinable thread | bounded join in shutdown | async keep-alive | spin stop/shutdown fixture (L4, final suite); **sequential only — no concurrent start/stop/shutdown race** | off-profile operation with applicable shared safety requirements satisfied — effective variants off; no production wall-clock bound; joinable-thread implementation |
| 26 | test hooks (`test_pause_*`, `test_wait_*`, `test_resume`) | harness only | harness-controlled | n/a | sync | used by all fixtures | off-profile exclusion/refusal |

Owner audit (from the implementation, refined by the caller audit below):
registered-slab operations (rows 2,3,7-16) hold a lease through GPU completion;
the wrap-cache and managed-copy operations (rows 5,17-24) copy or cache their
inputs and consume host output before return, so they need admission protection
but not a slab lease. The CPU-fallback owner requirement is a **caller-side**
obligation in `c/qwen36.c`: the mapping for a weight that was offered to Metal
must not be unmapped between a failed/resolved dispatch and the caller's CPU
read of the same bytes. Close that with a caller-held owner lease spanning both
paths, then add a deterministic unmap-vs-fallback fixture (row 27).

| 27 | CPU-fallback owner lease (`qwen36.c` callers) | caller-held registration | mapping spans Metal attempt + CPU fallback | n/a | sync | owner/mapping lifetime fixture (L2); R1b refreshes changed terminal caller slice accounting | qualified reachable — actual Metal driver `Error` untested; **UNTESTED — FAIL CLOSED ON OBSERVATION** (explicit qualification limitation, not a mandatory closure experiment) |

This matrix records the final dispositions from the historical lifecycle investigation. The status column reflects the verified classification for each operation relative to the accepted C2 candidate (`8ae111e2`) and the pinned ordinary E1 profile. Classifications are mutually exclusive:

- **Existing evidence applicable within tested scope** — retained evidence directly supports the tested property (1 row).
- **Qualified reachable** — operation is reachable in the pinned profile and evidence binds to current source (8 rows).
- **Shared safety obligation — evidence applicable** — shared admission/owner/drain requirements apply; retained evidence binds but requires independent scope-decision approval (2 rows: 3, 4).
- **Off-profile operation with applicable shared safety requirements satisfied** — dispatch path excluded from ordinary profile, but shared safety infrastructure (admission, owner, drain) remains applicable and evidenced (5 rows: 6, 10, 15, 16, 25).
- **Off-profile exclusion/refusal** — dispatch path excluded; unconditional refusal or explicit scope disposition recorded (12 rows).

Total: 28 unique operation entries (row 4a included within the 28).

Row 6 (slots) is classified as off-profile with shared safety satisfied; it is reachable in ordinary dispatch but not exercised by IQ2 registered slabs. Its shared safety requirements (refill-safe host mapping and drain) are satisfied by retained evidence; scope decision for linked off-profile dispatch required. Refill concurrency remains untested; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch.

Rows 15 and 16 (async) are not reachable in the pinned ordinary profile (ordinary IQ2 is synchronous); their historical `async2` contract was superseded by the `90a06330` final lifecycle suite and the `5e166d77` reviewed relink. The retained evidence for async begin/end/abandon comes from the later controlling evidence, not the historical `async2` interleaving.

Row 25 retains only the sequential spinner stop/shutdown/reinit case; no concurrent start/stop/shutdown race was exercised. Effective spinner/residency/untracked variants are off. No production wall-clock bound for a wedged worker is claimed.

Row 27's actual Metal driver `Error` remains **UNTESTED — FAIL CLOSED ON OBSERVATION** — an explicit qualification limitation, not a mandatory closure experiment. The investigation prohibits deliberate device faults.

No row is an automatic PASS; shared safety obligations (rows 3, 4) require independent scope-decision approval.

**Row 22 approved deferral.** Preserve `1de50cb5` as the source record of
the defective encoders. In that revision `cpy` binds
a four-byte scalar at index 3 where `a_copy` writes a destination buffer, and
leaves indices 4 and 5 unbound. `kv_clear` binds four integers at index 2
instead of the separate kernel arguments 2–5, and offsets the destination by
`from` inside a wrapper sized for only `to-from` rows. The kernel itself adds
`from` again. Neither path publishes copied output back to the host. This is
source evidence; the unsafe launches were not run. `kimi_k3.c` explicitly
keeps these writes/clears on CPU. The approved E1 behavior is refusal even
on an open device. E4 assesses whether to pursue E4.5; successful refusal
does not qualify a GPU KV implementation.

E1 diagnostic `c/.c30e-build/kv-refusal` exited 0 under a 45-second
process timeout. For a two-row operation at row one, the test separately
checked refusal and byte identity of both caches (including surrounding rows),
raw inputs and normalization weights after each call, before and after shutdown.

The follow-up isolated `c/.c30e-build/query-close` build defined
`COLI_METAL_LIFETIME_TEST` in both backend and owner fixture. It exited 0
within 45 seconds, including row 4 and the KV and partial-registration checks.

#### Lifecycle checkpoint `L1` — backend-wide admission and async handle (2026-12-03)

Implementation closed the two largest holes in the coverage matrix:

* `BackendCallGuard` now supports `detach()` into a heap token. `moe_block_begin`
  transfers its admission to the returned handle, so a pending handle is counted
  in `g_guarded_calls` until an exactly-once terminal. Added
  `coli_metal_moe_block_abandon` (explicit abandonment) and a magic check so a
  second `end`/`abandon` on a live handle is rejected; both terminals release
  admission once. `moe_block_end` now completes/scatters under the handle's
  admission, so shutdown cannot tear down shared state mid-completion.
* Added `BackendCallGuard` to every previously unguarded public dispatch entry
  point: `matmul`, `matmul_affine(_slot)`, `slot_register`/`slot_unregister`,
  `rmsnorm`, `add`, `silu_mul(_clamped)`, `rtop8`, `train_*`, `kv_write`,
  `kv_clear`, and all four KDA kernels (28 guarded entry points total). They now
  fail closed when shutdown has closed admission.
* `shutdown` joins the detached keep-alive spin thread (bounded 5 s condition
  wait) before clearing shared pipelines, closing the spin-vs-teardown race.
* Added the one-shot pause hook immediately before MoE command-buffer commit,
  enabling a controlled async-submission race.

Deterministic results (`c/.c30e-build/iq2_lifetime2_test`, 90 s process timeout,
exit 0): registration lifetime `ok`, 65/128 batch refusal `ok`, IQ2
shutdown/reinit `ok`, older GEMM shutdown `ok`, **async handle abandon `ok`**
(begin paused before commit; second begin refused after closed admission;
shutdown blocked while handle pending; abandon released it and shutdown
completed; reinit and a fresh begin/end returned the zero-weight output), and
**backend-wide admission `ok`** (nine formerly unguarded entry points all
returned 0 while a paused IQ2 call held admission, then shutdown drained).

Provenance SHA-256: backend source `c782bd5751ea2a390f26ddf855bc0a8dce5693589ff547c9b218155f48770e0f`,
header `2be5de7564a56f7a8ab79f2584fd5aa62ae5cceaddb1b299d114d308b1f537e9`,
test source `480d0725db9157f2c0809cd0c107bfeb09f6f0b4402d2d2d5b21415bca0b1a35`,
backend object `fbad7e3033346d571e70794ef54db7c064c2af4a45340f17aa14f4f97571fec2`,
test binary `6c23ac8fb93b9105f292d0d09f6c6a488a6cc7caa93e01a16da49d23986ff99a`.
Frozen binaries unchanged. Still open: CPU-fallback owner lease and
mapping-destruction/partial-registration fixtures, slot lifecycle fixture,
attn/layer/MoE controlled shutdown fixtures for the newly guarded operations,
and the full numerical/model-state qualification. Not an E1 safety pass.

#### Lifecycle checkpoint `L2` — CPU-fallback owner lease, mapping destruction, partial registration (2026-12-03)

Closed the caller-side owner obligation in the coverage matrix (row 27):

* Added `coli_metal_owner_hold` / `coli_metal_owner_release`: a caller-held lease
  on one exact registration, sharing the GPU lease counter, so `unregister`
  cannot drain or grant free permission while a caller spans a Metal attempt
  and the CPU fallback on the same mapping. `resolve` now shares the same
  `lease_range` acquisition path; no lease-less resolve was introduced.
* Wired the owner hold into `qwen36.c:matmul_d` for registered GGUF weights:
  acquired from `w->gq`/`w->gq_metal_len`, released on both the Metal-success
  and CPU-fallback paths. Frozen `c/qwen36` was not rebuilt or overwritten.
* Controlled results (`c/.c30e-build/iq2_owner_test`, 90 s timeout, exit 0):
  **owner/mapping lifetime `ok`** — an owner hold blocked unregister after
  retirement linearized while a new dispatch correctly failed closed; release
  let unregister drain, after which the mapping was freed, reallocated and
  re-registered with a working dispatch; **partial registration `ok`** — closed
  admission refused both registration and owner hold, reinit restored both,
  and re-registration after shutdown drain succeeded. All seven earlier
  fixtures still pass (registration lifetime, 65/128 batch refusal, IQ2
  shutdown/reinit, older GEMM shutdown, async handle abandon, backend-wide
  admission).

Provenance SHA-256: backend source `6d53849622f3cff085bb2f1f6661dac01d1d97f9720b60368645f2d07d77740c`,
header `aadbd3f45295add8406de71f2376588a0af221a9807f773b430b0bd46e44b18c`,
`qwen36.c` `689c6649642470d8bc27ce575fdb24749e8f1406f5612cea88968c5e194184c1`,
test source `bc25375a939caf0d5b817684da5039a8242676c66d8800f734253244839aee45`,
backend object `5b8681a1a2a5df325c79796d5b41be98d2e4814244666111c32ba0ce952e3402`,
engine object `f777fb8c0bcb99d62e3cb20c4936fa860d5833ca14fca7bd2e9345754cffb605`,
test binary `7c78be6603b542710feae882b8ac4004d94c2fc8ae814e9abc17b23e60c4cbee`.
Frozen binaries unchanged. Still open: slot lifecycle fixture, controlled
attn/layer/MoE shutdown fixtures for newly guarded operations, and the full
numerical/model-state qualification. Not an E1 safety pass.

#### Lifecycle checkpoint `L3` — fault terminal, full admission coverage, slot lifecycle (2026-12-03)

* Added harness-only `coli_metal_test_inject_moe_fault` to force the GPU-fault
  terminal of `moe_finish` deterministically (no crash, no real device error
  required). The async handle releases its admission exactly once on that path.
* Extended the backend-wide admission fixture to every previously unguarded
  entry point (affine/slot matmul, all training kernels, all KDA kernels,
  KV clear, plus MoE block/begin fail-closed), so all 11 lifecycle fixtures now
  pass in one bounded run.
* Added slot register/unregister/re-register and unaligned-refusal coverage.

Results (`c/.c30e-build/iq2_l3_test`, 90 s timeout, exit 0): registration
lifetime, 65/128 batch refusal, IQ2 shutdown/reinit, older GEMM shutdown,
async handle abandon, backend-wide admission, owner/mapping lifetime, partial
registration, **async handle fault `ok`**, **slot lifecycle `ok`** — all pass.
Attn/layer and sync MoE dispatch-race fixtures remain `partial`: their
admission gate is implemented and fail-closed-tested, but no valid full dispatch
race has been constructed. The coverage matrix above is updated in place.

Provenance SHA-256: backend source `e62b8e90c3d52cb10ce8d7630bf8106273f8eecf51be33316b048b30373ec91c`,
header `41e522ade50ebf9419149d3fc6ecbcba9a3d549e3f870b0af604cee3a49115a4`,
test source `72839642087f29b773666777fe02b6b82fda6adde55eea82d81367dac0a48dcc`,
backend object `af960d9463cf0ef8b7fcec92cde58eee8251bea657ec74bce53b10aa37b9cd80`,
test binary `d373cf5baa71260ccc0a11d0cffc2868cf32fc2d3527a86c2a3143f0a015346b`.
Frozen binaries unchanged. Not an E1 safety pass until the partial rows and
numerical/model-state qualification close.

#### Lifecycle checkpoint `L4` — synchronous MoE and spin shutdown (2026-12-03)

Using the existing MoE fixtures and the one-shot pre-commit hook, a synchronous
`moe_block` was paused after slab resolution, shutdown was observed to close
admission and block, the dispatch resumed and produced the expected zero-weight
result, and reinitialization succeeded. A spin-armed shutdown completed without
hanging. `c/.c30e-build/iq2_l4_test` exits 0 under a 90 s timeout; all 13
lifecycle fixtures report `ok`. Coverage matrix rows 13 and 25 are now `done`;
only the attn/layer full dispatch-race fixtures remain `partial` (their
admission gates are implemented and fail-closed-tested, but a valid full
dispatch fixture with the compiled GLM-5.2 shader dimensions has not been
constructed and is not claimed).

Provenance: backend object `af960d9463cf0ef8b7fcec92cde58eee8251bea657ec74bce53b10aa37b9cd80`
(unchanged from L3), test source
`dee99dbde917bf59709ed3dcd100800ff7d2da85aee204afe46d24194ab5d1f9`,
test binary `ccee41ea194daf6edb97e54dece37169a72dfd1459c8784790ef3fba3c8cb495`.
Frozen binaries unchanged.

#### Numerical and lifecycle extension (2026-12-03; not independent qualification)

- The previously uncommitted elementwise/KDA focused oracle is now validated
  by the isolated `make iq2-xxs-metal-test METAL=1` run. It reported:
  add `0` max absolute error, SiLU-multiply `1.192093e-07`, RMSNorm
  `4.768372e-07`, and page-aligned KDA L2 normalization `4.656613e-09`; all
  passed the recorded per-operation limits.
- The same run passed all retained lifecycle fixtures: IQ2 shutdown/reinit,
  old GEMM shutdown, async handle abandon and fault, backend-wide admission,
  owner/mapping lifetime, partial registration, slot lifecycle, synchronous
  MoE shutdown and spin stop/shutdown. This is broader public-operation
  numerical evidence, not independent E1 qualification or model-state proof.
- It also reproduced the approved 256x1 numerical exception and all existing
  65/128-row and 64-row GEMM boundary checks. The suite exited 0.
- Remaining E1 obligations are unchanged: close the attention/layer dispatch
  race fixtures, independently review the implementation and test evidence,
  complete model-state/speculative rollback coverage, and close the remaining
  numerical/C30d/privacy deliverables. No E2 work has begun.

#### Independent E1 review block (2026-12-03)

- Independent review of the implementation and test surface returned
  **BLOCKED**, not a qualification pass.
- Concrete lifetime blockers remain: `coli_metal_tensor_free` and
  `coli_metal_slot_unregister` rely on `metal_wait_idle()` and do not drain
  already-admitted dispatch scopes, so they can race tensor/slot teardown.
- Async MoE handle terminals delete state without a runtime terminal-consume
  guard; the API currently relies on caller convention for exactly-once use.
- The synthetic isolated suite does not qualify real-master prefill/decode/
  verify or speculative rollback. The attention/layer partial rows remain open.
- A post-review rebuilt isolated suite reproduced an `EXC_BAD_ACCESS`/ASan
  crash at copied-tensor teardown during `run_shape`; an earlier pre-review
  run exited 0. This is nondeterministic evidence of an unresolved teardown
  hazard, not permission to relax or waive it.
- Review-derived teardown and terminal edits were not retained: the source
  tree is restored to the known baseline, and no new implementation claim is
  added by the failed repair attempt.
- No source or frozen-binary change is preserved for the failed repair. E1
  remains safety-blocked; E2 and C31 placement work remain unauthorized.

#### Teardown crash repair (2026-12-03)

- Repeated baseline and ASan runs of the pre-fix isolated suite completed 20
  times each without an ASan or process crash. A crash is therefore
  nondeterministic evidence, not a reproducible deterministic defect on every
  rerun.
- A smaller controlled fixture now pauses copied IQ2 GEMV immediately before
  commit, starts `coli_metal_tensor_free` concurrently, and proves that free
  cannot complete while the admitted GEMV scope remains active. LLDB observed
  the free thread stop at `coli_metal_tensor_free` while the GEMV thread held
  the new shared admission gate. Releasing the GEMV resumed teardown.
- The repaired isolated build is 20-run baseline-stable in the repeated suite
  and the ASan instrumented backend/test pair reported no ASan defect through
  the copied-teardown fixture.
- Root repair: copied-tensor and slot teardown now take a unique write-side
  admission gate, wait for admitted dispatch/async scopes to drain, then
  invalidate/free backing state. Public dispatches hold a read-side gate through
  host output consumption. Async MoE end/abandon now use exactly-once terminal
  state and release admission. The spinner is joinable and shutdown joins it.
- This repair is a focused lifetime correction, not independent E1
  qualification. The remaining attn/layer race fixtures, full model-state,
  speculative rollback, and independent review/approval remain open.

#### Teardown serialization and async-handle continuation (2026-12-03)

- The repaired shared-read/unique-write teardown gate was tested against 200
  managed-copy operations while four slot register/unregister cycles ran.
  The deterministic stress fixture passed; there was no deadlock, mismatch or
  teardown completion before active dispatch cleanup.
- The first continuation exposed a stale async-handle guard count: `detach`
  removed a begin call from normal guard release without transferring the
  counter. LLDB and the lifecycle fixture found shutdown waiting on that stale
  count. The repair removes the detach from async begin and gives the returned
  handle a private shared teardown lease released exactly once by end or
  abandon. Normal public-call guard release is restored at begin return.
- Provenance: source `c/backend_metal.mm` SHA-256
  `929fee206f5ce06f3da48065f00c42f83a62bbc464e8ce4887f2363e72e60d39`,
  header SHA-256 `f62704804720caed5a8597cbd5ad973c28af42f84768652ea5e98cf72f76c1d5`,
  test source SHA-256 `2e7c88b45bc1b31037e2e36af04e34d8f9600c3ef3b894e8170b95341b05af7b`.
- A bounded isolated lifecycle suite passed one time and was repeated five
  times. It covers copied-tensor teardown, unrelated-operation stress,
  registration lifetime, IQ2/shutdown reinit, older GEMM shutdown,
  async abandon, backend-wide admission, owner/mapping lifetime, partial
  registration, async fault, slot lifecycle, synchronous MoE shutdown and
  spinner shutdown.
- The same suite passed under ASan with both `backend_metal.mm` and
  `test_iq2_xxs_metal.c` instrumented; no AddressSanitizer report was emitted.
- CPU tiny full-state fixture `qwen36_tiny_c` passed prefill interruption,
  KV-prefix reuse, continuation, DeltaNet and KV clearing with 0 failures.
  The identical fixture also passed with `COLI_METAL=1` requested in the test
  build, where the tiny dimensions/Metal eligibility took the retained CPU
  paths and reported 0 failures. This proves state fallback, not positive
  attention/layer GPU dispatch on the tiny model.
- `test_spec_draft` passed. Tier upload rollback (12 failure cases) and tier
  shutdown passed. These are supporting state/rollback evidence, not full
  independent E1 qualification.

#### Independent-review shutdown finding (2026-12-03)

- A second fresh read-only review found that `coli_metal_shutdown` could race
  `coli_metal_tensor_free`/`coli_metal_slot_unregister` because shutdown
  drained guarded calls but did not itself hold the teardown write gate.
- Repaired ordering: shutdown closes registry admission first, waits
  `g_guarded_calls` (including transferred async handles) to drain, then
  acquires the unique teardown gate before clearing shared device/pipeline
  state and releases the shutdown phase. Tensor/slot destruction waits while
  shutdown teardown is active, preventing a return-to-use race.
- Async end/abandon now owns exactly one terminal and releases the transferred
  guarded-call count; shutdown waits that terminal. Handles are not guaranteed
  to remain usable after shutdown/reinit. This is stricter and safer than
  terminal use across teardown.
- The lifecycle suite passed with a new async-begin/slot-unregister interleave
  and with shutdown admission ordering. All currently implemented lifecycle
  fixtures passed and were bounded by 180-second subprocess watchdogs.

#### Independent review follow-up (2026-12-03)

- A third fresh review found no remaining implementation-level lock or
  ownership bug in the final shutdown/admission ordering.
- It requested stronger async and overlap evidence and exact source hashes.
  The async fixture now asserts that shutdown remains blocked after begin
  returns until abandon releases the transferred handle count. The exact final
  source hashes and isolated binary hashes are recorded in this document and
  in `c/.c30e-build/crash-repro/final.provenance`.
- The exact final lifecycle binary passed under normal and ASan builds. It
  passed ten focused lifecycle rows plus the async transfer and copied/slot
  teardown stress fixtures.
- E1 remains not independently qualified: positive attention/layer Metal
  dispatch and full real-master prefill/decode/verify/speculative/ KV/DeltaNet
  state qualification require an applicable model fixture or runtime workload.
  The tiny CPU and requested-Metal fallback fixture is preserved as supporting
  state evidence, not positive GPU qualification.

#### Positive runtime dispatch qualification (2026-12-03)

- Existing `c/tests/test_backend_metal.mm` is a real 6144-D GLM/GLM-Mini
  shape harness. It includes positive fused-attention dispatches for S=1,
  S=3 and S=4, pos=0/12/37, per-row and grouped KV scales, CPU cache
  write-back comparisons, and MTP-style rows. A current `make metal-test`
  run passed all fused-attention cases, including `nerr <= 3.14e-5` cache
  and GPU output tolerances.
- The tiny `qwen36_tiny_c` fixture cannot reach positive attention/layer
  Metal dispatch: it has hidden=64, expert count=8, shared/intermediate=32,
  4 attention heads and 4/8-layer tiny dimensions, while the backend's
  fused attention/layer paths are compiled and dispatched for the GLM
  6144-D shape, 64 heads, 2048 q_lora, 512 kv_lora and 256-expert layer
  guards.
- A minimum full-layer harness was added to `test_backend_metal.mm` using
  the exact 6144-D decode shape, S=1 and S=4, page-aligned/registered
  zero int4 weights and CPU zero-weight oracles. The layer call returned
  success and shared-down output remained zero, so command dispatch/completion
  reached the layer path.
- Runtime observation exposed a real unresolved fused-layer RMS discrepancy:
  standalone RMSNorm passed with zero normalized error, while the layer's
  fused input/post RMS outputs differed from their CPU references at
  isolated elements (for S=1 4613 and S=4 4129/16893). Residual `x` and
  shared-down output matched. This is not waived or attributed to tolerance.
- The layer harness remains in the suite and currently fails; no full-layer
  positive parity claim is made. The missing `attn_scratch_reserve(S,T)` in
  the layer path was added after runtime tracing, but the RMS discrepancy
  persisted; the harness is not marked repaired until the copy/RMS tail is
  independently reproduced and fixed.
- No locally accessible production-compatible Qwen3.5/3.6 6144-D GGUF or
  container snapshot was found; only tiny safetensors and a 262 MB Nomic
  GGUF were present. Therefore full real-master prefill, ordinary decode,
  speculative verify, KV/DeltaNet model state and speculative rollback
  remain genuinely unsupported/blocked pending an applicable local snapshot
  or authorized maintenance-window workload. Standalone GPU KV remains
  deferred by existing policy.

#### Target applicability assessment: Qwen3.6-35B-A3B UD-IQ2_XXS (2026-12-03)

**Scope decision.** E1 is not a rehabilitation exercise for every historical
Metal backend capability. The mandatory C30e target is
`Qwen3.6-35B-A3B-UD-IQ2_XXS`, present locally at
`/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf`
(11,819,399,456 bytes; SHA-256
`627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`).
The model is hidden 2048, 40 layers, 256 experts/top-8, shared/intermediate
512, and 30 DeltaNet plus 10 full-attention layers. The engine's authoritative
GGUF configuration is preserved in
`/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri/config.json`.

**Existing applicable and reachable.**
- `matmul_d` is the target engine's common dense/DeltaNet/shared/GEMM entry
  point. In a GGUF build it tries `q36_iq2_xxs_metal_try` only for
  `GQ_IQ2_XXS`, `S==1`, integer activation geometry and opt-in
  `COLI_METAL_IQ2_XXS`; it retains a caller-owned owner lease across both Metal
  attempt and CPU fallback (`c/qwen36.c:2644-2665`).
- The target routed-expert gate/up/decode path is reachable through
  `moe_gq_decode` and `moe_gq_run`. Its gate/up matrices may be
  `GQ_IQ2_XXS`; `moe_gq_decode` may call the native IQ2 GEMV for each row
  while down/other formats stay CPU or structurally ineligible
  (`c/qwen36.c:6615-6639`, `6790-6878`, `6976-7004`). The target file's
  architecture inventory records the mixed format: expert gate/up IQ2_XXS and
  down IQ3_XXS in layer 0, with per-layer format diversity.
- D2/D3 batched IQ2 gate/up is bounded development only: it is opt-in behind
  `COLI_METAL_IQ2_XXS_BATCH` and `COLI_METAL_IQ2_FUSE_GU`, and currently
  activates only `S>1`/fused-ready shapes in `q36_iq2_xxs_metal_try2_batch`.
  It is applicable to prefill/verify only if every weight/activation and owner
  requirement is proved.
- The target LM head and dense projections can reach `matmul_d`; their actual
  formats determine eligibility rather than model-name assumptions. Eligibility
  must be printed by explicit fallback reasons and positive dispatch counters.

**Applicable but bounded research-enabling work.**
- D2/D3 batched gate/up for eligible target IQ2 experts in prefill/verify.
- One deterministic small target-model CPU/Metal smoke that proves backend init,
  at least one real IQ2 weight registration/resolution and command completion,
  and distinguishes that GPU dispatch from aggregate CPU work.
- A target-specific C30e counter manifest: requested Metal, init result,
  eligible/ineligible type, registered/unregistered, dispatch success,
  command completion and fallback reason.

**Structurally incompatible / other architecture.**
- `coli_metal_attn_decode` and `coli_metal_layer_decode` are hardcoded for
  hidden 6144, 64 heads, q_lora 2048, kv_lora 512, rope 64 and nope 192
  (`c/backend_metal.mm:1898-1903`, `2053-2120`). They do not match target
  hidden 2048, attention head_dim 256, kv_heads 2 or 30-layer DeltaNet layout.
- The failing 6144-D full-layer RMS fixture is therefore confined to the
  GLM-style fused attention/layer implementation and is not evidence of a
  defect in target Qwen3.6 attention or execution. It is retained, including
  the standalone-RMS pass and isolated fused-RMS discrepancy.
- Standalone GPU KV write/clear remain explicitly deferred; caller CPU writes
  remain authoritative. This is the existing conditional deferral, not a Qwen
  state waiver.
- Generic GLM/Inkling/F32/FP8/other-model Metal operations are not accepted as
  target evidence merely because their test suite passes.

**Uncertain / runtime-observation only.**
- Whether the target GGUF exposes enough eligible IQ2 gate/up matrices to
  produce repeated positive dispatches in decode/prefill/verify.
- Whether routed-expert down is IQ2 or mixed/ineligible for each layer.
- Whether shared-expert matrices and dense Q/K/V/lm_head formats qualify.
- Whether batched prefill/verify adds meaningful GPU participation or only
  submission overhead.
- Whether KV/DeltaNet state differs under Metal when no target Metal dispatch
  reaches it: such state is a CPU model-state contract, but no GPU fallback
  claim may be inferred from its output.

**Genuinely necessary E1 exit obligations for the target.**
1. Backend and registration lifetime: complete and pass the isolated
   teardown/admission, async, owner, shutdown/reinit and fault matrices.
   These apply because `matmul_d`, expert slab registration and mapping
   destruction are target code paths.
2. CPU-fallback owner lifetime: retain the exact model mapping across every
   IQ2 attempt and dequantized CPU fallback, including partial registration,
   reinit and free/unmap.
3. Target runtime dispatch: prove at least one real target IQ2 weight is
   registered and resolves to an actual command completion, while separately
   reporting phase and fallback. Metal requested alone is insufficient.
4. Target numerical and state: compare CPU vs Metal-enabled identical
   prompts/tokens for decode/prefill/verify where a target positive dispatch
   occurs; verify KV and DeltaNet snapshot/rollback consistency by actual
   forward observations. No tolerated difference may be invented.
5. Independent review: fresh review of source, logs, hashes and evidence.

**Genuinely irrelevant or safely deferrable to E2/C31.**
- Fused 6144-D attention/layer RMS qualification is outside target architecture
  and may remain a preserved diagnostic, not an E1 target blocker.
- Standalone GPU KV write/clear remain deferred under the approved safety
  refusal contract.
- Generic GLM training, standalone FP8/MLX affine, standalone elementwise
  parity, and 6144-D top-8/layer capability are not target applicability gates
  unless a target call site resolves to them.
- MTP head internals and speculative state remain applicable, but qualification
  is one target-forward/rollback gate, not rehabilitation of the generic Metal
  layer implementation.

**Proposed E1 exit criteria.**
- No eligible target IQ2 attempt can outlive or race mapping teardown,
  shutdown/reinit or async terminal handling.
- At least one real target model tensor is positively dispatched/completed
  on Metal; CPU fallback counters and reasons are complete for the same run.
- CPU-only and Metal-enabled target arms use identical model, prompt, snapshot
  and sampling state, with explicit output/logit hash or approved tolerance
  evidence for prefill/decode/verify applicable to observed GPU participation.
- KV and DeltaNet state consistency and speculative rollback are verified in
  the target forward/snapshot/rollback harness. “Blocked” is a reason E1
  remains open, never a substitute for qualification.
- All frozen binaries/config/services remain unchanged and all evidence is
  source/object/binary-linked.
- Independent review finds no unresolved applicability or safety finding.

**Minimum next work before E2 approval (corrected after independent review).**
1. First establish target owner/fallback/unmap safety, a source-linked isolated
   binary, and a tested phase-aware runtime preflight. A request for
   `COLI_METAL_IQ2_XXS=1` and `Q36_PERF_STATS=1` alone is insufficient:
   default zero-copy experts additionally require successful opt-in registration
   using `COLI_METAL_IQ2_ZC_REG=1`; existing counters cannot prove the required
   attribution. Check live service and memory state immediately before loading.
2. Only after the preflight passes, run bounded identical-state arms and record
   actual target expert or dense IQ2 registration, dispatch and completion
   separately by phase, including fallback and failure outcomes.
3. Confirm D2/D3 only if actual prefill/verify IQ2 rows are eligible and
   positive; otherwise record them as bounded potential, not a mandatory repair.
4. Add only the target-specific counter/phase manifest if absent; do not add
   another capability backend or permanent placement policy.
5. Preserve the 6144-D failing fixture and all historical evidence, then seek
   independent E1 approval. E2 remains prohibited until approval.

**Independent applicability challenge (2026-12-03).** The fresh
read-only reviewer challenged the target exit criteria for allowing
blocked KV/DeltaNet/speculative state to substitute for qualification.
That escape was removed: target state consistency and rollback must be
verified or E1 remains open. The reviewer found no other substantiated
finding requiring a change to the applicability classes or deferrals.

#### Target inventory continuation (2026-12-03)

- `c/tools/c30e_target_inventory.py` reads the GGUF tensor index without loading
  the model. It checks the dimensions of all 40 routed expert gate/up/down
  tensors and emits a JSON inventory explicitly marking model identity,
  registration, dispatch and runtime qualification **unverified**. On the
  local target path it reported 753 tensors, 39 IQ2_XXS gate/up candidate
  pairs and one IQ2_S pair; down is 37 IQ3_XXS and three IQ4_XS. This is
  static index evidence only, not coverage or execution evidence. Two unit
  tests pass, including refusal of a mismatched dimension.
- The default zero-copy path needs `COLI_METAL_IQ2_ZC_REG=1` as well as
  `COLI_METAL_IQ2_XXS=1`; registration must actually succeed. The existing
  counters do not comprehensively establish per-phase eligibility, registration,
  fallback, submission, and completion. The separate runtime gate remains to
  be designed, exercised with negatives and independently reviewed.
- Continuation incident: two short launcher invocations used the target model
  and the frozen production engine without first checking for another loaded
  model or using the required isolated binary. They did not establish GPU
  execution (the frozen engine is METAL=0) and are not qualification evidence.
  No service stop/restart was attempted. The post-run process check found no
  qwen36 process; `ollama ps` reported no loaded model at that later instant,
  which cannot establish the situation during the invocations. Frozen engine
  hashes were rechecked and remain `be461e0d…` and `f98b16a1…`. Future runs
  must verify the live memory/service state before loading and preserve services.
- Fresh independent read-only review of checkpoint `e32dc7d4` found the
  proposed smoke **not qualification-ready**. The non-fused two-GEMV expert
  path does not increment the expert GPU reason counter; the separate
  performance count lacks tensor/registration attribution. Multi-dispatch
  passes `count` to a boolean helper, so its performance counter increments
  once, not once per matrix. Attempt and reason counters use inconsistent
  units, a first successful GEMV may precede a second failure and CPU
  fallback, and prefill has no separate IQ2 performance phase. Missing
  at-exit fields cannot be interpreted as zeros.
- The review also confirmed that `matmul_d` can continue when its conditional
  owner hold is unavailable, and the existing owner fixture does not establish
  exclusion before pointer acquisition or exercise a CPU fallback reader
  against concurrent mapping destruction. Registration-failure and
  shutdown/reinit interleavings remain mandatory. These are safety evidence
  gaps, not a claim of a reproduced target crash. No target runtime evidence or
  post-inventory implementation has yet received independent qualification.

#### CPU fallback ownership observation

- A deterministic fixture `c/tests/test_qwen36_fallback_owner_observe.c`
  calls the real `matmul_d` with an unregistered IQ2 weight and S=2, pauses at
  CPU fallback, and calls the real `qw_free` concurrently. Harness-only hooks
  observe that free reaches the boundary immediately before `free(p)` while
  fallback is paused. The free hook holds the allocation until fallback
  completes; the fixture does not dereference freed memory. It reports the
  observed absence of exclusion, not a passing safety gate. The fixture
  represents a refused/unavailable registration through zero registered length;
  it does not yet inject the registration failure itself.
- The owner acquisition is conditional on `gq_metal_len` and does not provide
  exclusion when registration is absent. This establishes the limitation of
  the Metal hold for that controlled interleaving, not yet that a public
  engine API permits concurrent destruction. Dense GGUF weights are owned
  allocations; expert zero-copy mappings have a different lifetime path and
  still need their own actual fallback/unmap fixture. Audit engine/session
  destruction and admission contracts before selecting a repair.
- Isolated test build: `clang -O1 -DCOLI_METAL -ffunction-sections
  -fdata-sections -Xpreprocessor -fopenmp` with Homebrew libomp headers;
  `clang++ -std=gnu++17 -fobjc-arc -O1` backend; link with `-dead_strip`,
  libomp and Metal/Foundation/Accelerate. A Python 20-second subprocess
  watchdog reported exit 0 and the expected observation. Source SHA-256:
  `qwen36.c a244f3d07aaa6f0c9d706e835721eb441438daf83b8c2e89f1780c539aada4a4`;
  test `c493575d61d761e3819a53a3f9e10b2aac73d70ddf56d9ee7c924fe7c8b73acd`;
  backend `c01ed4f670a4101b45f40edcf29f7e25313dd6cd6058b6613b717ca329d52346`;
  isolated binary `b23b96c6ec5348c7ac33162c49b4c9c7e9081d30514f5d1a9f3dce38a1b8fb4e`.
  Fresh independent review of this observation and applicable API contract is
  pending. No full target model was loaded in this continuation.
- The fresh independent review concluded that the internal observation does
  not establish a supported public-lifecycle defect. Segment close refuses
  live sessions, but its session destruction/close are not synchronized with
  concurrent calls; Edge close also has no visible concurrent-call admission.
  Public headers do not clearly promise concurrent destruction. A per-weight
  lock alone would not protect whole-engine/session lifetime. Review also found
  unbounded fixture condition waits, thread creation inside `assert`, and the
  implicit Metal-only build requirement. The fixture now uses timed waits,
  executes thread operations outside assertions, and explicitly requires
  `COLI_METAL` and assertions. Its isolated rerun with Metal requested off
  exited 0 under a 20-second watchdog. These changes do not close the ownership
  gate: actual registered/refused dispatch and expert mapping paths, public
  lifecycle contract and independently reviewed safety evidence remain open.
- A new controlled direct-call fixture
  `c/tests/test_qwen36_registered_fallback_owner.c` exercises the real
  `matmul_d` S=2 CPU fallback with a successfully registered IQ2 `QW`.
  While the reader is paused before CPU computation, `qw_free` retires the
  registration; the backend retirement hook fires and the free-boundary hook
  has not fired. Resuming the reader produces the expected zero outputs and
  allows destruction to finish. It exited 0 under a 20-second subprocess
  watchdog with `OMP_NUM_THREADS=1`, `COLI_METAL_IQ2_XXS=0`; backend init and
  registration were explicitly checked. This is a registered owner-hold
  interleaving, **not** a failed attempted GPU dispatch, expert mapping
  destruction, or proof public concurrent destruction is supported.
  Built isolated with `COLI_METAL` and `COLI_METAL_LIFETIME_TEST`, clang
  `-O1`, libomp, and the `-O1` Objective-C++ Metal backend; test SHA-256
  `3d37388fbfc16c36897e9932f1d5c9818708dde4b135889b1f66ed9bc875f9f5`,
  backend source `c01ed4f670a4101b45f40edcf29f7e25313dd6cd6058b6613b717ca329d52346`,
  engine source `a244f3d07aaa6f0c9d706e835721eb441438daf83b8c2e89f1780c539aada4a4`,
  binary `861d1be6e61fc392b8d97851ee5b32c8a9ac461f0efb22b477649dad4581f21e`.
  Independent review is pending; ownership remains unqualified.
- Independent review identified a false-positive window in that first run:
  the retirement notification precedes entry into the lease-drain wait. The
  initial run does **not** establish that unregister observed an outstanding
  lease. A revised test-only, registration-specific hook observes a nonzero
  lease under the registration mutex at the actual drain point; the free hook
  also prevents an accidental use-after-free in failure cases. The rebuilt
  fixture passed under the same 20-second watchdog. This strengthens only that
  controlled registered, CPU-fallback case; mutation testing and fresh
  independent review remain outstanding.
- A fresh read-only review found no blocking lock-order or interleaving issue
  in the revised test-only drain hook; it does not qualify other ownership
  paths. The reviewer noted the all-zero numerical check was weak. The fixture
  now uses valid nonzero IQ2 weights and inputs, checks a nonzero finite CPU
  reference, and requires byte-identical fallback outputs. The isolated
  rebuilt test passed within the same watchdog. The test is still manually
  built; mutation coverage and integration in a qualification runner remain open.
- Read-only production lifecycle audit: CLI/serve use a static process-owned
  model, not Segment or Edge; the zero-copy expert mappings are process-global.
  Segment rejects sequential close with live sessions but its session counts
  and close/use operations are not synchronized; Edge close has no in-flight
  drain and the headers do not promise concurrent destruction. These facts
  require a precise supported-caller contract and relevant tests, not an
  assumption that a per-weight lock protects the engine. A separate optional
  safetensors fd-indexed mapping-cache reuse concern was identified in the
  Segment audit; its applicability to this target GGUF path is unestablished.
- Synthetic expert fixture `c/tests/test_qwen36_expert_zc_fallback.c` maps two
  IQ2 experts, deliberately conflicts with a prior registration, checks
  transactional refusal and preservation of that prior registration, then
  invokes engine `moe_gq_decode` for a mapped expert and compares its CPU
  result with a copied-weight reference. A bounded rerun exited 0 and reported
  max difference 0, reference maximum 487.549; the reason report showed two
  attempts and one not-registered branch. Unmapping follows computation
  sequentially. It does **not** establish concurrent unmap safety or target
  GPU completion. Test SHA-256
  `563e76616ca36898d33abab444098c3e1d190c9aff457586f6e883a99a8682d3`;
  isolated binary
  `571715f11edd7b215ceeea3c8064fc7461247326287ed3e47c8888452aef90f6`.
  The binary's build was not source-manifested; a fresh independent review of
  the fixture and a reproducible source-linked rebuild remain required.
- Independent review corrected the previous description: its synthetic IQ2
  down matrix could itself attempt Metal despite gate/up refusal, and its
  copied-weight oracle shares engine quantization and kernels. The revised
  fixture uses target-representative IQ3_XXS down, checks that the gate range
  can be registered before the conflicting registration attempt, checks both
  unpublished ranges, asserts gate/up fallback counter deltas, and requires
  byte-identical mapped-versus-copied results with nontrivial signal. This is
  an offset/composition comparison, not an independent quantization oracle;
  nor does it pinpoint the exact staging failure. With a clean child environment,
  `OMP_NUM_THREADS=1`, it exited 0 under a 30-second watchdog: max difference
  0, max reference 1074.13. It still unmaps sequentially.
  Rebuilt with clang `-O2 -DCOLI_METAL` and a separately compiled clang++
  `-std=c++17 -O2 -DCOLI_METAL` backend, libomp and Metal/Foundation/
  Accelerate/MetalKit. SHA-256: test
  `098db14a2264f8d0a21877c79d614378ec8d5bc206f45536be73f422c0b691bf`,
  engine `a244f3d07aaa6f0c9d706e835721eb441438daf83b8c2e89f1780c539aada4a4`,
  backend `c0612be8f5aee994af8c05bc90c0bdf1f648e8abaa0cdff38519dc9491ab5cb7`,
  backend object `274d5dd8381a92c758905ea010accb4523062d14dd980d6aaccad7c83c4446a3`,
  binary `66fd7a818eafcb02f878cec7f90f4f46b9c0b75e7cbdc760abd2d30e3a134374`.
  Revised fixture requires independent review. Ownership gate remains open.
- Fresh independent review accepted the revised fixture's **narrow sequential
  claim** and found no blocker in that claim; it independently verified source
  hashes, not the binary or execution. It emphasized that neither intentional
  conflict as the exact refusal cause nor concurrent unmap, independent
  numerical correctness, attempted GPU dispatch, or GPU lifetime is proved.
  `c/tools/c30e_owner_fixtures.py` now builds all three focused owner fixtures
  and their backend in a new temporary directory, uses a restricted child
  environment and individual timeouts, and explicitly says the result is not
  E1 qualification. One run completed all three fixtures successfully. This
  runner is not a source-linked evidence manifest and requires independent
  review. Further applicable lifecycle and ownership gates remain open.
- An independent reviewer reran `c/tools/c30e_owner_fixtures.py`; all three
  fixtures built and passed, with no blocking runner defect found. The runner
  requires `/opt/homebrew/opt/libomp`, not an arbitrary Homebrew prefix, and
  its timeouts terminate the immediate child only, not necessarily all compiler
  descendants. These limitations are explicit in the runner; this review is
  not approval of the E1 ownership gate.

#### Target production ownership decision and acceptance matrix

The user has explicitly decided that concurrent model destruction during
active inference is **not** a required capability of target Qwen CLI/serve.
Do not infer the same contract for unrelated public adapters. The production
CLI/serve model is static and process-owned; the target GGUF expert shard
views are process-global. `gguf_zc_init` unmaps only a partially staged shard
when initialization fails, before it reports success; the production source
has no other `g_zc_map` unmap or `coli_metal_shutdown` call. These observations
are source-backed, not a substitute for an in-flight execution test. Normal
serve handles requests before reading the next request or EOF; abnormal process
termination is not a graceful backend-drain guarantee. Detached worker and mux
paths require their own applicable analysis. No use-after-close permission is
implied.

| Target obligation | Specific acceptance evidence / criterion | Status |
|---|---|---|
| Production mapping lifetime and no concurrent model destruction | Verify actual CLI/serve ownership, mapping initialization/failure unwind, worker and serve/mux teardown; exercise mapped expert fallback during the process-owned lifetime, and independently review the absence of an early release path. | Approved for process-owned CLI/serve; forced termination not graceful drain |
| Registration transaction and failure | Synthetic mapped expert: force conflicting registration; observe expected conflict after prior staging; no newly published owner; prior registration remains; mapped CPU fallback equals same-kernel copied input. | Passed and independently reviewed; synthetic same-kernel comparison |
| Registered CPU fallback owner | Registered QW CPU fallback reaches lease drain with nonzero count; reader finishes before free. Also test an eligible, attempted registered GPU dispatch that fails and falls back correctly. | Both focused cases passed; failure fixture independently reviewed, pre-submit injection only |
| Registered GPU work lifetime | Existing deterministic acquire/retire/complete and shutdown/reinit fixtures must pass against the source-linked candidate and receive applicable independent review. | Passed and reviewed as synthetic backend evidence |
| Async/fault/abandonment | Reuse existing backend terminal and shutdown fixtures where the target uses those APIs; record applicability and exact test outcome, without claiming non-target API paths are target GPU execution. | Target uses synchronous IQ2 calls; shared-backend tests passed |
| Shutdown and owner exclusion | Demonstrate actual production shutdown ordering and either drain or process-owned lifetime, including admitted work and mapping protection. Test backend shutdown/refusal interleavings on applicable paths. | Approved for process-owned CLI/serve; no concurrent close or forced-termination guarantee |

The independent review approved this finite target CLI/serve ownership matrix
after the conflict and provenance follow-up. This approval does not apply to
other APIs, waive target numerical/model-state gates or authorize full-model
execution.
Target `qwen36.c` calls the synchronous IQ2 GEMV and multi APIs and has no
`coli_metal_moe_block_begin` or abandonment call; generic asynchronous MoE
terminal behavior is not itself target execution evidence. Backend teardown
and shared admission still need relevant tests. `serve_mux` observes EOF,
stops admitting new input and continues active rows until none remain before
return; the detached PILOT worker retains the static model and process-owned
mappings until process exit. This is source analysis, not a claim that
forced termination gracefully drains commands or that a standalone concurrent
backend shutdown is a supported serving lifecycle.

The controlled `test_qwen36_iq2_dispatch_fallback.c` first positively
completes a real registered Metal GEMV, then injects a one-shot backend
failure after slab resolution and **before submission**, calls actual
`matmul_d`, checks byte-identical CPU fallback output, and observes the
owner lease at unregister's drain while fallback is paused. A fresh read-only
review found no blocking fixture or hook issue; it does not establish a
command-buffer fault or post-submission failure. The four-fixture owner runner
passed after the edits settled. Its earlier failed build while the test hook
was being edited was an invalid interleaved build, not a regression result.
The mapped-expert fixture also now decodes expert 0 and evicts it for expert 1
before its copied-weight comparison; unmap remains sequential.

Separately, the source-linked `C30E_LIFECYCLE_ONLY` IQ2 fixture passed under a
90-second watchdog, including registration lifetime, IQ2 shutdown/reinit,
copied tensor teardown, admission stress, async abandon/fault, MoE and spinner
shutdown. This is focused backend evidence, not full target execution. Built
with clang `-O1 -DC30E_LIFECYCLE_ONLY -DCOLI_METAL_LIFETIME_TEST`, libomp,
and the separately compiled Objective-C++ `-O1` test backend. SHA-256:
backend source `35e588127202a098a3c006ba5b803471de10bac1fc73d9ced528241cac69fb94`,
header `2e725f275a38fdda843b319d3d2e20d0267385f5a31b66c022a1912d45a1ca6e`,
lifecycle source `2e7c88b45bc1b31037e2e36af04e34d8f9600c3ef3b894e8170b95341b05af7b`,
backend object `ffffe03fd660901c8758f45bb47ef6d31dbbef6249eb1987ac814e43abf43390`,
binary `31d649470cff71e6f87387801880b4034879bd0005d5b0157bb77011ce0cc887`.
Current-candidate applicability and ownership-gate review remain pending.

The independent matrix review accepted production process-owned mapping
lifetime, registered CPU fallback, applicable synthetic GPU lifetime,
async applicability and shutdown for the stated CLI/serve contract. It
blocked on proving the registration-conflict path and on source-linked
four-fixture provenance. The new test-only overlap hook records the expected
up-range against the intended existing range **with a prior staged range**
inside `stage_registration`; the fixture requires that observation, refused
publication and preservation of the prior owner. The four-fixture runner now
prints JSON records for source, backend object and test binary SHA-256 and
successful exit codes; the settled candidate passed all four. It does not hash
every transitive header and deletes temporary binaries; preserve the printed
manifest if repeating a qualification run. Key identities: engine
`a244f3d07aaa6f0c9d706e835721eb441438daf83b8c2e89f1780c539aada4a4`,
backend `a828429d7cdc4e038bf1ab771c5aafb54d8d3286a53178cf74da431961198104`,
header `737c28c4a61737c69407fcecd2f7ad628487b3ad31a5f64f1e4b1d306b304d94`,
backend object `62b2ea9467bef6ad7a4aea67137b4110002231b5d76f9e0f101f81badcd22a0e`,
expert test `0150c6becf8c7680bcb732aa2657180015aff55f266e4440658a85a73cc2e7c0`
and binary `f83bcc7805f38d4fb0f2d5b33a820b555bbec25ae6566f6775c1666ccb8d1fb9`.
Registered fallback test source
`3a9d2230632661e4486ed40514f921f36995584e7512fdadb9f282fbf6ff6bef`,
binary `06494629bc7996c96432d8f7186f6fdfd455f2d920ae98090049ea0969b129ad`;
dispatch-failure test source
`374fd7ce618040516dd71ece7b01c592f92039dfb6fef0640bc3036e9d9165e9`,
binary `db0719157e82455dc647ff46ef708e67ae9430262757b365d9704aabf64b2a60`;
unregistered observation source
`f4236ec4ba32059fc204ffdf652415dd22e77a636c6a3f6c1d76304bfde17277`,
binary `4f0b8955ed4124386de7db333e6eabe419b1c813e0a054ba0c9b844d982ea775`.
The lifecycle-only suite was relinked with the same backend object and rerun
under 90 seconds, exit 0, binary
`a899c69b6558bb2ba85d20f582efc84f979ed0152054b695d77af719857ab61a`.
The fresh independent reviewer reran the four fixtures and confirmed the
documented source, object and binary identities. They approved the target
CLI/serve ownership gate within the stated process-lifetime contract. They
retained the transitive-header and temporary-binary provenance limitations.
This is neither a target-model execution result nor E1 numerical/state approval.

#### E1 accounting and preflight continuation

The target CLI/serve ownership gate has been approved within the process-owned
contract; phase-aware accounting and runtime preflight are now the active work.
`c/tools/c30e_e1_preflight.py` is a deliberately fail-closed scaffold, not a
working qualification gate: it verifies only executable file shape/location and
a temporary evidence-directory write/read. It always reports `ready=false`
because source-to-binary binding, model identity, effective configuration,
registration/dispatch accounting, memory/service safety, evidence capture and
numerical/state-comparison readiness have no trusted integration yet. Six
focused tests pass, including negative path and hard-link cases; they do
not establish those missing integrations. Independent review confirmed the
scaffold blocks but noted that executable shape/location and temporary
write/read do not establish provenance, isolation, durability or future
writability; the hard-link check was added after that review. It still cannot
accept or verify an effective runtime configuration.
Do not load the full target model or describe this scaffold as a preflight pass.

An initial partial legacy IQ2 ledger change was challenged in independent review:
it altered historical C30d counter units and output, cannot reconcile discarded
partial GPU work with final CPU fallback, and its accumulator-only test misses
actual call sites. Do not treat it as phase-aware execution accounting. Preserve
the C30d contract and use separate E1 evidence with explicit units and final
outcomes; the accounting change is under revision.
The challenged partial change was subsequently removed; `qwen36.c`, its
Makefile and the phase2 fixture are restored to the checkpoint's legacy
counter signature and behavior. The existing phase2 stats fixture rebuilt
in isolation and passed. No complete E1 accounting exists yet.
The separate header `c/c30e_e1_iq2_accounting.h` and its synthetic unit test
are preliminary accounting groundwork only; they are not wired into the
engine, cannot establish registration or dispatch, and have no target runtime
evidence. An isolated strict-warning ASan/UBSan build and run passed. Fresh
independent review of the state model and its unit semantics is pending before
any integration or qualification claim.
The first independent review required explicit output-row-dot-product units
(`matrices × activation rows × output rows`), overflow checks, operation
boundaries matching whole-pair fallback, mixed-format separation and explicit
unknown failure. The groundwork now includes checked geometry conversion,
64/65/128-row and first-GEMV-success/second-failure abstract cases and an
unknown-failure reason. The strict-warning ASan/UBSan test passes again. It
still relies on caller-owned synchronization and truthful completion reporting,
has no runtime call sites or transitive provenance, and cannot establish
registration, phase attribution, CPU completion or GPU dispatch. The revision
is awaiting independent review.
The follow-up review accepted the unit, per-operation overflow, chunk-fallback
and unknown-failure model but found stale output on conversion failure,
unrepresentable opaque failure before begin, tests disabled by `NDEBUG`, and
missing successful multi-chunk and aggregation-overflow cases. The standalone
revision clears outputs on failed arithmetic, adds checked aggregation and
opaque pre-begin failure, refuses `NDEBUG` tests and exercises those cases.
The strict-warning ASan/UBSan fixture passed. These are synthetic primitives;
exclusive record ownership, truthful completion, synchronized publication,
mixed-format attribution and actual engine/backend integration remain required.
Checkpoint `47db0490` preserves that standalone revision. The continuation
then added a separate runtime ledger in `c/qwen36.c`, behind no change to the
legacy C30d counters: eligible/noneligible, GPU-success, CPU-fallback and
first-GEMV-success/second-failure pair outcomes are recorded as
`matrices × activation rows × output rows` output-row dot products. A
`Q36_E1_ACCOUNTING=1` opt-in report publishes phase-specific final GPU/CPU
totals and invalid records; it does not pass the preflight or assert numerical
state correctness. The standalone accounting fixture and the existing
`qwen36-phase2-stats-check` phase-counter fixture pass. Runtime call-site
integration is under review; source/binary provenance, target-model identity,
effective configuration, KV/DeltaNet/speculative state and independent
qualification remain open.
The continuation fixture pass additionally ran the existing speculative draft,
speculative decode-state, DeltaNet batch and tier rollback fixtures; those
passed as supporting CPU/state evidence. A fresh
`make iq2-xxs-metal-test METAL=1` run rebuilt and ran the isolated suite; its
GEMV/numerical outputs and all lifecycle rows printed `ok`, but the suite
process exited 1 at the preserved incompatible 6144-D/fused-layer boundary,
matching the documented unresolved RMS qualification. This is not an E1 pass.
The suite exit is therefore recorded only as a general-Metal regression
diagnostic. It is not a Qwen3.6 target blocker: checkpoint `e32dc7d4`
explicitly confines 6144-D/GLM fused attention and layer dispatch to a
structurally incompatible deferred class and makes target IQ2 GEMV,
registration, target forward/state and speculative rollback qualification
mandatory instead.

#### Target runtime accounting and real-model smoke (2026-12-03)

A source/current-candidate build was made outside `c/` and left frozen
`c/qwen36*` binaries unchanged. The target GGUF and tokenizer opened
successfully with 753 tensors and the authoritative 40-layer qwen35moe
configuration. With `COLI_METAL_IQ2_XXS=1`,
`COLI_METAL_IQ2_ZC_REG=1`, the real run registered 78 zero-copy ranges
(5149.22 MiB) and the integrated E1 ledger reported no invalid records and
positive completed GPU work:

- Greedy Metal arm: decode 16,293,888 GPU rows; verify 4,088,832 GPU rows;
  CPU fallback 2,792,448 verify and 1,540,096 other rows; no discarded GPU
  work.
- Greedy CPU-only arm: 8,847,360 CPU verify rows and 2,621,440 CPU other rows;
  no registrations or GPU rows.

The identical prompt and greedy setting produced different continuations:
the Metal arm selected `Mike/mike1965`, while the CPU arm selected
`James/james1965`. This is not numerical equality evidence and leaves
E1 numerical, KV/DeltaNet and speculative rollback qualification blocked.
The result does prove real target IQ2 registration and command completion;
it does not approve E1, the 6144-D fixture, or any target state waiver.

The accounting implementation was reconciled after this smoke:
batched chunks now aggregate as one logical operation, a later chunk failure
publishes earlier completed GPU work only as discarded work, CPU fallback
publishes recomputation as whole-operation CPU units, and the report includes
registration state/interval/failure/byte provenance. The standalone primitive
and `qwen36-phase2-stats-check` pass partial-GPU and unregistered-reason cases.

#### Runtime preflight qualification status

The preflight is fail-closed and now has a `c30e-e1-preflight-v2` manifest
mode. The manifest requires exact source/binary/model/config hashes and
independent evidence-path/hash pairs for effective configuration,
registration/dispatch, memory/service safety, evidence capture, numerical
comparison, KV/DeltaNet state and speculative rollback. Missing or incomplete
manifests block readiness. Passing the binary/executable and evidence-directory
checks, or passing the isolated Python fixture suite, is not a runtime
qualification pass. The real target dispatch evidence is preserved, but no
manifest can currently be marked ready because CPU-vs-Metal greedy equality,
target KV/DeltaNet snapshot/rollback and independent review remain unresolved.

#### Session close checkpoint (`86997a92` continuation; 2026-12-03)

**Applicability correction.** The 6144-D fused RMS discrepancy remains an
unmodified general-Metal/GLM diagnostic. The accepted Qwen3.6 applicability
decision in `e32dc7d4` explicitly defers this structurally incompatible path;
its failing suite status must not be reported as a Qwen target failure or used
to block target-specific E1. Preserve the fixture and its failure unchanged.
The general Metal test command still returned nonzero, although its IQ2 GEMV
numerics and listed lifecycle rows reported `ok`.

**Verified target smoke and provenance.** The isolated candidate was built to
`/tmp/qwen36-c30e-05d23ea4`; its SHA-256 is
`833b8897cd46d0831677e90283c8510502b3c8fc1abc1f1a042c40580de66c46`.
The source `c/qwen36.c` used by that build hashes to
`8d9a7ad5051c499fff5c7e3eefca3b6aae35c5b763d70a542893466641d05817`.
The target GGUF hash remains
`627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`;
its engine config hash is
`264950fd24740fe57bf451737bf31bf423210a9d8d9949718b2289ecc3016096`.
The 8-token prompt file hash is
`e524a3e93d601f929dbb2024705646e9f847820d832a89418f5245da6c6568af`.
With Metal and zero-copy registration requested, 78 target gate/up ranges
registered (5,399,347,200 bytes); the E1 report showed `registration_state=1`,
78 intervals, zero registration failures and zero invalid operations. The
greedy Metal run recorded 16,293,888 decode GPU units and 4,088,832 verify GPU
units, plus CPU outcomes in verify/other; a separate CPU-only run recorded
CPU work and no registrations. The logs are outside the repository at
`/tmp/c30e-e1-evidence/qwen36-metal-greedy.log` and
`/tmp/c30e-e1-evidence/qwen36-cpu-greedy.log`, with SHA-256 values
`445e4943ccdd8995c9847a46302a2328840e29e8b66c7a82d8b9d0c6c3e76943` and
`cc4b0156eb7350bb404890e3efbab5a61817bb9ad2c9aff212effdad0333cf77`.
The arms used the same target, prompt, candidate and greedy setting, but
produced different continuations (`Mike/mike1965` versus `James/james1965`).
Therefore these runs prove positive target dispatch/registration only; they
fail to establish CPU/Metal numerical parity or model-state equivalence.

**Accounting limitation found on source review.** C30d's legacy counters and
output remain unchanged. The E1 ledger has checked units, phase buckets,
registration linkage, batched-chunk aggregation and a synthetic partial-GPU
test that separates discarded GPU work from whole-operation CPU recomputation.
However, current runtime helpers record CPU fallback outcomes at the point the
Metal attempt declines/returns failure, before the caller executes the CPU
recomputation. Thus the current `CPU` totals are fallback-intent/accounting
events, not proof that CPU completion succeeded. The real target smoke showed
no discarded partial-GPU work; the injected two-GEMV failure and batched
mid-chunk failure have not been driven through actual runtime call sites.
Phase attribution is tied to the engine's phase variable, but separate
prefill-phase positive dispatch has not been demonstrated (the current target
run reported decode, verify and other). Do not use this ledger alone as
complete final-outcome or per-phase qualification evidence.

**Preflight trust limitation.** The v2 preflight checks hashes and required
fields, but the manifest's `passed` fields and evidence references are supplied
by its author. There is no signature, trusted producer, independent-verifier
identity or runtime binding that authenticates those claims. It remains a
fail-closed input validator/scaffold, not a genuinely qualification-ready
preflight. The seven Python tests only establish rejection behavior for
incomplete/unverifiable inputs.

**Preservation and status.** Frozen binaries were not modified:
`c/qwen36` SHA-256 `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`,
`c/qwen36.c30d` SHA-256
`f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`.
The qualified C30d baseline and existing service configuration remain
preserved. The target smoke exited and the Ollama process remained running
with no loaded model; no service interruption was performed. E1 is **not
qualified**. Open gates are final CPU-fallback completion accounting,
runtime-path partial completion/discarded-work exercise, prefill attribution,
CPU/Metal target numerical parity, target KV and DeltaNet snapshot/rollback,
speculative rollback, authenticated/source-linked qualification evidence and
fresh independent review. No E2 or C31 work is authorized or begun.

**Precise resume point.** Start from the next committed checkpoint after
`86997a92`. First correct and test the E1 runtime accounting boundary so a
record is finalized only after successful CPU recomputation (or a surfaced
CPU failure), and prove partial GPU completion/discard/recompute through the
actual target call path without changing C30d semantics. Then resolve the
preflight trust/provenance boundary. Do not repeat target experiments until
those changes are reviewed and the supervised run procedure is approved; the
next target run must capture prefill as well as decode/verify and compare
identical deterministic state, including KV/DeltaNet and speculative rollback.
The GLM fixture remains preserved and out of the Qwen E1 gate unless new
contradictory applicability evidence appears.

#### Bounded CPU/Metal first-divergence continuation (2026-12-03)

This is **diagnostic E1 evidence, not independent qualification**. No frozen
binary, C30d evidence, config or service was changed. Starting checkout
`c4f968a6` was clean apart from pre-existing untracked work; frozen
`c/qwen36` and `c/qwen36.c30d` still hashed
`be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`
and `f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`.
The target GGUF/config and prior dispatch evidence above remain preserved.
Immediately before loading, `ollama ps` had no loaded model, `ps` showed only
the resident Ollama service (no qwen36 engine), and `memory_pressure -Q`
reported 71% system-wide free. No service restart or concurrent target load
was requested. Runs were isolated, sequential and subprocess-time-limited.

First, the preserved isolated executable `/tmp/qwen36-c30e-05d23ea4`
(SHA-256 `833b8897…`) ran the same eight-token prompt twice per backend,
`N_NEW=2`, greedy, `OMP_NUM_THREADS=1`, lookup/MTP and disk prompt cache off,
with the same binary and config. Each backend's two final logit files and
last-forward layer files were byte-identical; cross-backend files differed.
These **free-generation** dumps do not by themselves establish the same
second-token input or a GPU fault.

To remove that ambiguity, `c/qwen36.c` now has an opt-in, compile-time-only
`C30E_FIRST_DIVERGENCE` diagnostic. In a cold reference/PPL run it dumps the
single-token layer-0 MoE input, quantized activation codes/scales, selected
expert IDs, gate/up output before activation, activation and CPU down output
to a caller-specified private binary file. The normal build has no such
instrumentation. It also reports the existing E1 ledger on this PPL early
return **only in the diagnostic build**; legacy C30d reporting is unchanged.
Raw dumps contain model intermediates and must remain private, outside
version control. `DUMP_LAYERS` records three last-row stages per layer.

The diagnostic binary was built entirely under
`/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/opencode/c30e-first-divergence/`;
the final engine build command, source/binary hashes and per-run hashes are
retained there in `final-summary.json` (the earlier `build.json` describes
an intermediate build, not the final diagnostic binary). Final diagnostic
engine source SHA-256 `c/qwen36.c` is
`fc4ddfb81669a0c49fc88d6eccd9daf333529d655095cf4a5f9c8a8eb151413f`;
binary SHA-256 is
`9da233953494ce303e49368a7003689d5f5b11ff4392bf2f22493234f7e676a6`;
backend source is `a828429d7cdc4e038bf1ab771c5aafb54d8d3286a53178cf74da431961198104`.
All four diagnostic runs used one reference JSON
(`replay.json`, SHA-256
`bd41ee31941c5ad2fadc9fe6cc60c7dbfd05e610d5448d5900f5fcb2222b9a75`)
with identical eight prompt IDs and two fixed continuation IDs, and the same
isolated executable, `PPL=1`, `OMP_NUM_THREADS=1`,
`COLI_PROMPT_CACHE=0`, `COLI_LOOKUP=0`, `Q36_MTP=0`,
`Q36_E1_ACCOUNTING=1`; only `COLI_METAL_IQ2_XXS` and
`COLI_METAL_IQ2_ZC_REG` changed together (0/0 versus 1/1). Each
CPU run and each Metal run independently exited 0 with **byte-identical
operation and 120-stage layer dumps within its backend**. The CPU
operation SHA-256 is `9b7c87cb…` (twice), Metal `26e51322…` (twice).
An additional 0/1 registration-requested/GPU-off arm also matched the CPU
operation and layer files byte-for-byte, ruling out the registration request
alone for this particular replay. In that arm registration had no intervals.

The fixed-token layer comparison first differs at record 2: layer 0 after
MoE/residual addition. The preceding DeltaNet output and post-DeltaNet
residual are byte-identical. Operation comparison within that MoE call:
eight selected expert IDs, input float32 row, quantized input bytes and all
quantization scales are byte-identical across arms. The first differing
operation is **gate/up projection**, before activation and down: first
different entry is the first selected expert's gate lane 4
(`-0.1443991363` CPU versus
`-0.1443991661` Metal); the maximum absolute gate/up difference is
`9.536743e-7`, or `1.882e-7` normalized by
`max(1, max |CPU gate/up|)`.
Activation and CPU-down outputs subsequently differ; the first differing
layer-0 MoE residual has maximum absolute difference `1.490116e-8`.
The Metal PPL arm reported 78 registered intervals, zero registration
failures/invalid operations, and 1,373,184 completed GPU output-row-dot-product
units versus zero for CPU. PPL currently attributes these units to `phase4`
(`other`), **not** decode: S=1 forward geometry alone is not reliable
phase-aware ledger evidence. No proof of KV/DeltaNet snapshot equivalence or
speculative rollback follows from the identical first two layer records.

This locates the **earliest observed computational difference within the
instrumented replay** at the IQ2 gate/up output from identical quantized
input, not at text sampling. The CPU row path
(`qwen36.c:gq_rows_u` / `ggml_quants.h:gq_rows_f8`) and Metal kernel
(`backend_metal.mm:mm_iq2_xxs_gemv`, per-lane accumulation plus `simd_sum`)
use different reduction arrangements; small floating-point variation is
plausible and this difference is well below the existing `1e-5`
Metal-versus-integer fixture gate. That source observation is **not** a
proof that every difference is benign or that either result is the correct
reference. No kernel repair or tolerance change is justified by this replay.
The prior 64-token `Mike`/`James` split, first differing token/logit margin,
prefill/verify phase attribution, final CPU completion accounting,
state/rollback, preflight trust and independent E1 review remain open.

#### Fixed-prefix amplification, first token split and state probes (2026-12-03; diagnostic)

**Status: E1 remains blocked.** This continuation used only isolated,
compile-time-gated diagnostic builds. It did not change production binaries,
the preserved 64-token logs, C30d, the running service, numerical tolerances
or any kernel. No independent review or approval is claimed. Raw binary
intermediates, token IDs and state hashes remain in the private temporary
directory named in the previous section, not in version control. The
`continuation-manifest.json` there records input/build/run file hashes and
effective diagnostic settings (SHA-256
`00b1289830be4f5392cf9ee43693411f9e8d7461bb0d25e81bd09c522e9f0b23`).
The last fully matched controlled series used the same isolated binary for
CPU and Metal (`qwen36-trace-v8`, SHA-256
`ffbe226d4c2c1a407909e97236b934560c866607d1c4559aac48c0e06f46383d`,
source `c/qwen36.c` SHA-256
`5b472fe1abea2d2f523e7520181039301cc1084f93a0231d9640bdd840e0a9c0`).
`backend_metal.mm` stayed `a828429d…`. All reported runs exited zero under
bounded subprocess timeouts. The external manifest is diagnostic provenance,
not an authenticated preflight or independent verifier.

Diagnostic-only hooks now record the top two token logits and margins, all
layer last-row residual stages with `(position, row count)` frames, routed
expert IDs/weights, and per-layer hashes of live DeltaNet recurrence/conv and
the consumed attention KV rows. The latter are byte hashes, **not**
numerical-equivalence tests; hashes distinguish state but cannot quantify a
difference. Additional bounded reference/PPL probes force a two-row verify
at one position and either retain both rows or restore the first row using
the existing snapshot/rollback path. A separately marked probe disables
native IQ2 only while one ordinary token is computed. These hooks exist
only under `C30E_FIRST_DIVERGENCE`; they are not a serving observer or E2.

The 40-token free-generation comparison used one eight-token prompt,
same isolated binary, `OMP_NUM_THREADS=1`, cold float16 KV, MTP off and
the engine's default lookup speculation. CPU and Metal chose the same
tokens through output position 35. **First choice split: position 36.**
CPU chose token ID 41, logit `14.5822535`, over ID 44 at
`14.5087070` (margin `0.0735464`); Metal chose ID 44 at
`14.4367828`, over ID 41 at `14.0870142` (margin `0.3497686`).
The earlier 64-token text divergence is consistent with this split, but
its original concurrency and full logit series were not archived; these
40-token settings constitute a new bounded reproduction, not retroactive
proof of the old run's first split. A repeated instrumented Metal run
reproduced all 40 token/logit records byte-for-byte. Top-token hashes:
`split-cpu.tokens` `a75b7f5c…`, `split-metal.tokens` `3d30991e…`.
The competing logit displacement is far larger than the layer-0 gate/up
roundoff and cannot be called a last-bit output tie.

**Replay-control correction.** A first `.json` reference replay inherited
the engine's float32-KV oracle default, unlike CLI text mode's float16 KV.
It diverged at position 11 and is retained as a *mismatched-configuration
negative control*, not a CPU/Metal finding about the 64-token smoke. Every
subsequent paired reference replay explicitly sets `Q36_KV=f16`,
`COLI_LOOKUP=0` and a cold prefix. The fixed input contains the identical
eight prompt IDs and the first 29 CPU-selected continuation IDs
(`prefix36.json`, SHA-256 `6441dd98…`). This holds the input sequence
constant through the split regardless of each arm's preferred next token.
Under ordinary single-row forwards the CPU and Metal arms both prefer ID 41
at position 36: CPU `14.5822535` versus ID 44 `14.5087070`;
Metal `14.3488970` versus ID 44 `14.3347368` (only `0.0141602`
margin). Their logits, routed experts and state still differ. In the
matched prefill, the earliest observed layer-stage difference remains
layer 0 post-MoE, after byte-identical DeltaNet output and residual.
Differences subsequently amplify through layers: at position 34 the
ordinary CPU/Metal routed-expert IDs first differ at layer 3. On a
last-row layer dump the maximum absolute residual-stage difference
reaches `0.3814` during prefill and `1.4155` at position 11. These are
model-wide observations, **not** approved tolerances or proof of a
faulty IQ2 kernel. Ordinary-path state hashes later differ in both
DeltaNet and attention KV layers, so state parity is not established.

**Speculative interleaving and cause boundary.** In the instrumented
free Metal run that retained the original token trace, a two-row verify at
position 34 rejected the drafted second row; rollback reported
`kv_len=35` and prefix length 35, then the next ordinary row advanced
to 36. The accepted/rejected draft counts and verify schedule depend on
runtime gating: a later heavier router-instrumented run chose a different
schedule. Do not compare unlike speculative schedules as if paired.
The two-row verify's first row versus the ordinary one-row Metal forward
first differs at layer 1 post-MoE by `3.72529e-9`; by layer 5 it chooses
different eighth routed experts. This changes downstream DeltaNet/KV
state even when the token prefix is fixed.

To remove schedule ambiguity, matched-binary (`v8`) reference probes at
position 34 used the same float16-KV prefix on each backend. **CPU**:
two-row acceptance versus two ordinary rows had identical hashes in
all 30 DeltaNet recurrence/conv and all 10 KV layers; the next top-two
logits were identical. Rejection/rollback after the first row likewise
matched all state hashes and the ordinary top-two logits through position
37. **Metal**: acceptance versus two ordinary rows differed in 29
recurrence, 26 conv and 8 KV layers; rejection versus the one-row
ordinary state had the same mismatch counts. After the rejected probe,
position 36 changed from ordinary ID 41 over 44 (margin `0.0141602`)
to ID 44 `14.3909664` over 41 `14.2631855` (margin `0.1277809`).
Temporarily declining IQ2 Metal on only the ordinary position-34 forward
also changed its later choice to ID 44 (margin `0.2003202`), supporting
backend/path-dependent amplification rather than registration alone.
This does **not** show that the two-row GPU kernel is wrong: default
multi-row verify and one-row Metal decode take different CPU/GPU
projection paths. Nor do hash mismatches alone demonstrate a broken
rollback swap; the first-row state may already differ *before* the swap.
The target **model-state/token equivalence gate fails as tested**;
an approved error/acceptance contract and independent numerical oracle
would be needed to decide whether the path dependence is tolerable.

**Phase and remaining gates.** The CLI's E1 ledger positively reports
registered/completed GPU work, but reference/PPL reports all its IQ2 work
under legacy `phase4` (`other`): it bypasses `q36_spec_begin` and thus
`q36_perf_init`, and the existing E1 ledger reuses that legacy phase
variable. Even in the free run prefill sits under `phase4`; verification
can be reported under `phase3` when performance stats are enabled.
The new diagnostic frame's row count does not independently qualify
phase attribution, and the ledger still records fallback intent before
successful CPU recomputation. These accounting boundaries are **open**;
do not relabel `phase4` as proven prefill, or silently change C30d's
historical counters. Full target numerical/model-state qualification,
speculative equivalence/rollback review, preflight authentication and
independent E1 review remain required. E2 and C31 remain prohibited.

#### E1 execution-path localization follow-up (2026-12-03; unqualified)

The isolated follow-up ran ordinary and controlled two-row verification on
the **same** Metal-capable diagnostic binary with the same `prefix36.json`,
`Q36_KV=f16`, `OMP_NUM_THREADS=1`, disabled lookup/MTP, and a cold model.
Both runs reported the same token/logit records before the injected
position-34 verify. The matched per-layer residual dump (`2048` float32
components per stage) found its first first-row difference at **layer 0
post-MoE**: maximum absolute `3.7252903e-9`; the sublayer output and
pre-MoE residual at that layer were identical. By layer 12's sublayer
output the largest difference exceeded `0.00218`; by layer 39
post-MoE it was `0.54272`. The first difference in the *selected set*
of eight routed experts was at layer 24 (ordinary expert 142 versus
verify expert 224 in the eighth slot); smaller weight and ordering
differences appeared earlier. Thus recurrent/attention propagation
can amplify earlier arithmetic differences before a changed top-k set;
expert selection is not the sole cause.

The ordinary `S=1` routed path invokes the native Metal IQ2 gate/up
GEMV. With the default `COLI_METAL_IQ2_XXS_BATCH` disabled, the
`S=2` routed path declines that Metal batch and computes gate/up on
CPU. This is an **observed change of arithmetic implementation**, not
evidence that either IQ2 kernel violates its operation-level numerical
tolerance. An opt-in `COLI_METAL_IQ2_XXS_BATCH=1` control also differed
from ordinary: its first first-row residual difference moved to
layer 2's sublayer output (`2.98e-8`), and position 36 preferred ID
44 over 41 by `0.0162992`. It does not supply an equality oracle
or cure the path dependence.

Snapshot instrumentation measured each recurrent and convolution
array *before* rejection, then compared those same arrays to the live
state *after* the existing pointer swap. All 30 recurrence and all 30
convolution snapshots were restored **exactly**; the first-row
snapshot already differed from ordinary one-row state in 29
recurrence and 26 convolution layers. Truncating the logical KV
length to the accepted first row solely for observation showed all
10 attention KV-layer hashes identical immediately before and after
rollback. Eight KV layers already differed from the ordinary one-row
forward before rollback. The prefix lengths returned to 35, and
the next row advanced to 36. This excludes an incorrect snapshot
swap or missing KV-tail truncation in this particular controlled
case; it does **not** qualify other rejection depths or independently
establish an acceptable numerical contract for the accepted prefix.

A separate E1 ledger change in `c/qwen36.c` now tracks explicitly
selected prefill/decode/verify phases independently of optional
`Q36_PERF_STATS`, without changing the legacy C30d phase counters.
For this matched reference rejection with `Q36_PERF_STATS=0`, the
diagnostic report was `prefill GPU:1081344/CPU:1540096`,
`decode GPU:8945664/CPU:0`, `verify GPU:372736/CPU:282624`
output-row-dot-products (`invalid=0`). This was **partial phase
evidence** from the pre-completion-fix build. Its CPU entries were
reported at GPU-dispatch time, before successful CPU recomputation.

The target exposes a real *speculative-equivalence* failure against
the engine's documented guarantee that a verify does not change
ordinary greedy output: fixed-prefix rejection changes the
position-36 preference (ordinary ID 41 over 44 by `0.0141602`;
rejected ID 44 over 41 by `0.1277809`). A numerical difference
between legitimate CPU/GPU operations is **not**, by itself, a
kernel defect. The smallest fail-closed repair for the identified
contract is to decline **both** lookup and MTP drafts when native
Metal IQ2 experts are active. Single-row Metal decode remains on;
CPU and other backends retain their prior speculative behavior.
This intentionally sacrifices speculative throughput on this
target until a separately qualified rowwise verify path exists.
The `v12` isolated binary's 40-token Metal text replay with explicit
lookup on and off exited zero and emitted identical token/logit traces
(SHA-256 `1391f75332fa7bf870b339fd5218049949d4ce523661f90198a04b399e3bfa82`);
the position-36 choice in both was ID 41 (margin `0.0141602`).
Ordinary and manually injected rejection in that build reproduced
the prior paired traces byte-for-byte, showing that this safety
policy does not hide or rewrite the diagnostic path.

The E1 ledger now defers every CPU fallback outcome until the caller's
CPU recomputation returns successfully. A compile-time-only
`C30E_ABORT_CPU_FALLBACK` probe exited `77` immediately after the
first declined target Metal batch and before CPU recomputation;
its report counted three completed GPU operations
(`prefill GPU:3072`) and **zero** completed CPU units. Normal
replays exited zero with `invalid=0` and stable phase totals:
`prefill GPU:1081344/CPU:1540096`,
`decode GPU:9265152/CPU:0` for ordinary PPL;
the rejection probe moved `319488` GPU decode units into
`verify GPU:372736/CPU:282624` with a correspondingly shorter
decode phase. This establishes the local publication boundary, not
independent coverage of all dispatch/failure sites or lifecycle
safety. Do not promote this candidate until preflight trust,
fault/async/owner tests, wider numerical/state controls, and an
independent review are complete.

The next decode-accounting control found that CPU-only routed
single-row decoding bypassed the IQ2 attempt helpers entirely and
was absent from the E1 ledger. The candidate now reports that
successful direct-CPU work at the end of the routed projection, not
as a Metal fallback. The isolated `v15` CPU 40-token run kept the
original `split-cpu.tokens` trace byte-for-byte, actually performed
six speculative verifies, and reported
`prefill CPU:2621440`, `decode CPU:10223616`,
`verify CPU:11141120`, with GPU zero and `invalid=0`.
The paired Metal run reported `prefill GPU:1081344/CPU:1540096`,
`decode GPU:12460032/CPU:0`, no verify, and reproduced the
ordinary-Metal tokens exactly. These are observed output-row-dot-product
totals, **not** an audit of every possible fallback or an approval of
the remaining state differences.

Private provenance for this follow-up is
`/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/opencode/c30e-first-divergence/e1-path-localization-manifest.json`
(SHA-256 `fb2f583cb749e29a2979af707481bab382bc7622863ae47c8d886bf223a4a3d6`);
the final isolated `qwen36-trace-v15` is
`40b905f62c80953d217c01e0b3e6a59919b389519352978a375c5cebfbf85981`.
The previous frozen binaries were rechecked unchanged. The
`c/tests/test_c30e_e1_iq2_accounting.c` state-machine test and the
target-inventory/preflight unit tests pass; neither substitutes for
an authenticated target preflight or independent E1 review.

**IQ2-only correction after the `v15` control:** format-ineligible
non-IQ2 projections had also contributed CPU units to the E1 ledger.
The candidate now excludes those operations and, for mixed gate/up
types, counts only the IQ2 matrices after CPU completion. The same
40-token `v16` runs exited zero and preserved their CPU and Metal
token traces byte-for-byte. Corrected CPU totals were
`prefill CPU:2555904`, `decode CPU:10223616`,
`verify CPU:10862592` (`invalid=0`); corrected Metal totals were
`prefill GPU:1081344/CPU:1474560`,
`decode GPU:12460032/CPU:0` (`invalid=0`).
`qwen36-trace-v16` SHA-256 is
`157916f9d222201b92a4df1db09d63cb3f6207de060828ff900637deca19c95d`.
The amended private follow-up manifest SHA-256 is
`fb2f583cb749e29a2979af707481bab382bc7622863ae47c8d886bf223a4a3d6`.

**Decision boundary, not E1 approval:** the safety policy resolves the
demonstrated greedy/speculative split by declining Metal speculation;
it does not establish CPU/Metal ordinary-path model-state equivalence.
The observed CPU/Metal differences under the *same* token prefix
still require a numerical acceptance contract grounded in an
independent oracle, including recurrent/KV state magnitude and
further context lengths. The completion-abort probe covers a
pre-CPU branch, but actual second-GEMV and later-batch-chunk failures,
discarded GPU work, unmap-vs-fallback, and all other fault/async
coverage are not independently qualified. The preflight manifest
still has author-supplied `passed` fields rather than a trusted
producer/verifier or runtime binding. An independent reviewer and
the authority/trust root for qualification evidence must be
designated before any E1 approval; do not self-certify this
continuation or start E2/C31.

#### Independent E1 continuation from checkpoint `77f7f13d` (2026-12-03; diagnostic, not qualification)

**Checkout and preservation.** Verified branch `feature-IQ2_XXS`, HEAD
`77f7f13dbc2df02712761e7e2507b8888017eeb2`; `77f7f13d` is HEAD and the latest
checkpoint. Tracked files were clean before this continuation. Existing
untracked `.meta-store/`, `c/.c30e-build/`, model/binary files, logs, C30d
artifacts and unrelated documents were not modified or staged. Frozen
`c/qwen36` and `c/qwen36.c30d` still hash to
`be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91` and
`f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`.
No target model was loaded. At the read-only safety check, `ollama ps` showed no
loaded model, only the Ollama service process was present, and system-wide free
memory reported 68%; this is a point-in-time observation, not a preflight pass.

**Numerical and state reassessment.** Re-read the isolated `v16` manifests, raw
operation/layer dumps, phase logs, current CPU IQ2 decode path and Metal shader.
The paired diagnostic evidence uses the same executable/model/prompt and fixed
prefix, float16 KV, one OpenMP worker, cold state and no lookup/MTP; repeated
CPU and Metal arms are internally byte-identical in the recorded operation and
layer dumps. In layer 0, input row, selected expert IDs, quantized input codes
and scales match; gate/up output is the first differing operation. The existing
recorded max absolute difference there is `9.536743e-7`; this is far below the
focused operation gate but does not bound propagated model-state error. The
CPU and Metal paths decode the same IQ2_XXS grid/sign representation and apply
the same quantized activation/scale factors, but accumulate/reduce in different
floating-point arrangements. That makes reduction-order rounding a plausible
hypothesis, not an independently established explanation or correctness
oracle. No SIMD/kernel change or tolerance relaxation was made.

The fixed-prefix verify comparison still shows a first-row layer-0 post-MoE
difference, then amplification before some router top-k memberships diverge.
The prior controlled snapshot probe found exact restoration of its measured
DeltaNet/conv snapshot arrays and unchanged KV prefix length after the tested
rejection; mismatches versus ordinary state already existed before the rollback
swap. This supports a distinction between speculative-state propagation and a
rollback-swap defect for that one rejection depth only. It does not establish
accepted-prefix equivalence, acceptable numerical bounds, other reject depths,
or general KV/DeltaNet consistency. Metal's `S=1` routed gate/up path and
`S=2` CPU fallback use different arithmetic implementations; enabling the
batched GPU path changes the observed divergence location but is not an oracle.
The temporary lookup/MTP safety gate remains required. The original free-run
first split and its historical logs remain separate from these controlled
fixed-prefix findings.

**Accounting and phase attribution.** Independent source review found that
`serve_mux` uses `q36_step_rows` for ordinary batched decode without entering
`q36_spec_begin`; this path did not set the independent E1 phase and could
inherit `prefill`. Added an explicit `E1_PHASE_DECODE` assignment at that
shared decode entry. `qwen36.c` compiles with the Metal/QPACK configuration, and
`make -B qwen36-phase2-stats-check` passes after revising the fixture to invoke
the real phase setter and assert pending CPU fallback is unpublished until
completion. This source correction is compiled but not runtime-qualified under
`serve_mux`; there is no claim that phase attribution is now complete for every
request/lifecycle.

The E1 ledger retains final CPU accounting at the caller's successful
recomputation boundary. Strengthened `test_qwen36_iq2_dispatch_fallback.c` to
assert that its injected **pre-submit** registered IQ2 failure and successful
CPU fallback yield one completed CPU unit, zero completed GPU/discarded units,
zero invalid records and no pending operation. The focused four-fixture owner
runner passed with this assertion, including registered CPU fallback lifetime,
pre-submit failure fallback, and mapped-expert sequential fallback. These tests
are source-linked by the runner for source/object/binary hashes, but temporary
binaries are removed and transitive headers are not all hashed. The standalone
accounting state-machine test and nine preflight/inventory Python tests pass;
they do not authenticate a manifest or qualify target runtime capture. The
preflight's author-supplied `passed` fields remain an unresolved trust boundary.
The injected failure is before submission, not a command-buffer fault; actual
second-GEMV and later-batch-chunk failure paths and surfaced CPU failure remain
open. The master’s earlier dispatch-abort probe tested the publication boundary,
not those runtime failure paths.

**Decision and next discriminating work.** No full-model replay was repeated:
the preflight does not authenticate claims, and another target run would repeat
known symptoms without establishing a better reference. Before such a run,
independently review a small operation-level oracle that reconstructs the
IQ2_XXS dot from the same packed weights and exact recorded activation codes,
using controlled summation order/precision variants; compare that oracle to CPU
and Metal for identical gate/up rows and verify the diagnostics are
mutation-sensitive to a changed weight/code/scale. Keep the model-state test
separate: after the primitive's result is characterized, compare ordinary and
verify first-row residuals plus numeric DeltaNet/KV state at controlled
rejection depths, with identical input/configuration and no router-instrumented
schedule changes. Do not interpret hashes as numeric distance. Continue the
separate runtime accounting thread with actual second-GEMV/later-chunk
pre-submit failures and surfaced CPU failure; then obtain independent review
and a trusted evidence authority before any target-model retry. E1 remains
blocked; frozen artifacts and service remain unchanged.

#### Independent E1 continuation from `11e74a5c` (2026-12-03; diagnostics, not qualification)

**Remote and preservation.** Verified `feature-IQ2_XXS` at `11e74a5c`; fetched
`fork/feature-IQ2_XXS`, confirmed it was an ancestor, pushed by fast-forward,
then fetched again and verified local and remote refs identical (`0/0` ahead /
behind). No merge, force-push, or destructive reconciliation occurred. Frozen
`c/qwen36` / `c/qwen36.c30d` remain SHA-256
`be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91` /
`f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`.
Untracked artifacts were not staged. No target model or serving workload was
started.

**Independent same-input IQ2 instrument.** Added
`c/tests/test_c30e_iq2_same_input_oracle.c`, an isolated diagnostic source. It
independently quantizes activation rows with scalar max/round/clamp code and
asserts its codes/scales are byte-identical to `gq_act_set`. Its scalar
weight-side reconstruction decodes each 66-byte/256-value block, reads four
byte indices and four seven-bit sign selectors per 32-value sub-block, and
forms integer dots from the shared canonical grid/sign tables and exact
recorded activation codes. A second grouped integer calculation is cross-
checked against long-double elementwise reconstruction. Mutation controls
change one packed weight byte and one activation code and require changed oracle
outputs.

The first hand-written scale derivation was wrong and produced invalid rational
oracle totals; it was rejected before interpretation. The corrected scale is
`d * (0.5 + nibble) * 0.25`. The current fixture uses `I=2048`, `O=512`, two
activation rows, a registered aligned synthetic matrix, and compares the CPU
integer reference, single-row Metal GEMV, batched Metal GEMM, and diagnostic
oracle on identical bytes/codes/scales. On this synthetic fixture, CPU output
for row zero is bit-identical between S=1 and S=2; Metal row zero is bit-
identical between S=1 and S=2. Maximum normalized distance from the float-scale
double oracle was `2.55e-7` for CPU and `8.36e-8` for Metal. These are
fixture-specific observations, not acceptance tolerances, not validation of
model-level state, and not a replacement for the established CPU reference.
The instrument shares the canonical grid/sign tables, so it does not certify
their external provenance. Source SHA-256 at the successful run was
`07924d4c9cfe360292fe204523f7414859d4bc8754d30a8f1e04f0e824d8a1a1`; temporary
backend object and executable hashes are not retained in a durable signed
manifest. Independent review remains pending.

**Single-row/multi-row causality boundary.** The same synthetic activation rows
and packed weights feed both CPU S=1/S=2 and Metal S=1/S=2. The two row modes
match bitwise for this API workload. This rules out a general claim that D2's
Metal batch kernel necessarily changes row arithmetic. It does not explain the
prior target model verify discrepancy: target ordinary decode can use the
Metal one-row path, while default S>1 gate/up verification falls back to the
CPU batched path; routed experts, row selection, and their downstream
recurrent/KV state differ. D3 multi-matrix dispatch is separate. The
model-level speculative divergence remains real and unexplained; no arithmetic,
tolerance, or acceptance contract changed.

**Second-GEMV and later-chunk fallback controls.** Extended test-only fault
injection to fail the Nth registered IQ2 GEMV after resolve and before submit,
and added a bounded `c/tests/test_qwen36_iq2_fault_accounting.c` harness. In the
second-GEMV case, the first of two gate/up calls completes, the second refuses,
and the actual fallback wrapper recomputes both outputs on CPU. It verifies
byte-identical CPU outputs and reports `CPU=2`, `DISCARDED_GPU=1` in
output-row-dot-product units. In the later-chunk case, S=65 causes the first
64-row pair chunk to complete; the injected second chunk refuses before
submission, and the wrapper recomputes the whole operation. It verifies
byte-identical outputs and reports `CPU=130`, `DISCARDED_GPU=128`. These are
isolated synthetic engine-call controls, not target-model execution or
post-submit command-buffer faults. A Metal command-buffer terminal fault is
still untested for this synchronous IQ2 path.

**CPU fallback failure investigation.** A controlled allocator failure
reproduced a foundational silent-success case: `gq_matmul_f32` could fail to
allocate per-thread row scratch, leave output rows untouched, yet return
success; an E1 caller could then publish CPU completion. It now propagates a
failure status if any worker lacks row scratch. Separately, the generic integer
`gq_row_all` path silently returned without output when its thread-local
`gq_tbuf` allocation failed; because this void API cannot report failure, it
now aborts visibly rather than allowing callers to count incomplete CPU work
as complete. Successful arithmetic is unchanged. The isolated
`c/tests/test_c30e_iq2_cpu_oom.c` verifies normal CPU output, float fallback
failure status with untouched sentinels, and expected fail-loud behavior of the
generic row scratch path in a child process. This host's native fused NEON IQ2
path does not use `gq_tbuf`; the forced generic-path child is not NEON
allocation-failure coverage. It does not test memory pressure under a target
model run or certify all allocator-failure paths.

**Mux phase and pending-record concurrency.** Extended
`c/tests/test_qwen36_phase2_stats.c` to call the actual `q36_step_rows` entry
with a zero-layer synthetic model, verify it moves E1 attribution from prefill
to decode, and check finite logits plus KV-prefix/row bookkeeping. The focused
phase test passes. This is direct function-entry coverage, not a live `serve_mux`
request. Source inspection finds `serve_mux` enters `q36_step_rows` serially on
the request loop and `layers_forward_range` iterates layers serially; inner
kernels can use OpenMP. A Metal fallback pending record occurs after each
synchronous failed GEMV in one operation before its CPU recomputation. The
suspected concurrent TLS-pending collision is therefore not demonstrated in
this mux caller path. Keep other callers and any future parallelized forward
path under review; do not promote the accounting design based on this limited
source trace.

**Evidence authority and status.** Experimental authorization allowed these
isolated diagnostics and narrow fail-closed fixes; it does not certify evidence.
No independent reviewer or trusted signing authority authenticated this
continuation. Nine preflight/inventory Python tests, the phase/accounting test,
the allocator-failure test, the oracle fixture, and both fallback fault cases
pass. The preflight still accepts author-supplied `passed` claims and is not a
qualification-ready trust root. No full target model was re-run. E1 remains
unqualified; ordinary CPU/Metal state divergence, numeric state bounds,
post-submit fault behavior, independent review, authenticated provenance, and
broader target applicability remain open. Preserve the safety gate and frozen
artifacts; do not start E2 or C31.

#### E1 fresh-engineer diagnostic and allocation follow-up (2026-12-04)

At remote checkpoint `8033ab74`, the uncommitted diagnostic edit had unused
decode flags, literal `\n` output, incomplete consumption accounting and a
duplicated evidence section. Replaced its per-call logs with an opt-in
`Q36_IQ2_VERBOSE` summary. Requested and backend-initialized are distinct;
eligible/ineligible count attempted matrices; a successful synchronous API
return establishes dispatch, completion and host result, but not downstream
consumption. Failed calls cannot establish whether submission occurred.
Previously completed rows discarded on whole-operation CPU recomputation are
reported separately in output-row-dot-product units. CPU fallback is counted
only after the recomputation returns; gate/up consumption is marked after
the activation actually reads its outputs. The latter is a code-path marker,
not yet an independently exercised target-model fixture. The grouped S>1
path **can dispatch Metal** with registration and batch opt-in; it is not
universally CPU-only. The legacy C30d counters and speculation safety gate
remain untouched.

The prior allocator correction remains: float-reference scratch failure returns
nonzero after the parallel region and the void generic row API emits an
unconditional fatal diagnostic and aborts if its thread-local scratch is
unavailable. Neither path claims incomplete CPU output as success; successful
arithmetic was not modified. The grouped expert path now also checks the
status of its generic CPU gate/up and down matrices and exits rather than
consuming incomplete output; the integer-act void path remains fail-loud.
Normal and `COLI_METAL` engine builds linked into
isolated `.c30e-build/qwen36.e1-normal` and `qwen36.e1-metal` before fixture
runs; the Metal backend and qpack objects were compiled separately in that
directory. The only backend compiler warnings were SDK deprecations.

Isolated `test_c30e_iq2_cpu_oom` passed normal output, float fallback
failure/sentinel preservation and the expected child SIGABRT for generic row
scratch. `test_qwen36_phase2_stats` passed. The test-hook backend and
`test_qwen36_iq2_fault_accounting` passed twice (`OMP_NUM_THREADS=1`):
verbose off/on produced identical fixture stdout; off emitted no verbose
summary; on reported six eligible matrices, two successfully returned GPU
matrices, four completed CPU fallback matrices and 128 discarded GPU row dots
(the fixture resets its phase ledger between the two fault scenarios). The
separate E1 ledger reported `decode=GPU:2/CPU:130/DISCARDED_GPU:128`,
`invalid=0`. The same fixture checks successful Metal paired output against
the CPU reference byte-for-byte after both injected pre-submit failures.
These are synthetic tests; post-submit faults, target-state parity, real
gate/up consumption and independent qualification remain open. Frozen
`c/qwen36` and `c/qwen36.c30d` hashes remain `be461e0d…` and `f98b16a1…`.
No target model was loaded, and E1 remains unqualified.

#### Bounded review follow-up to `8bf6d4a6` (2026-12-04; not qualification)

- `moe_vk_gq_cpu` had three unchecked `gq_matmul` returns in non-Metal builds;
  the Metal branches already exited without context. All six branches now use
  one checked CPU projection helper. It leaves successful arithmetic unchanged,
  and an invalid type in the isolated fixture exits with a gate-specific fatal
  diagnostic. The `moe_vk_gq_cpu` → `moe_vk_run` → `moe_ex` forward chain returns
  `void`, with no supported matrix-failure unwind or request `ERROR` contract.
  A real server-side CPU allocation failure therefore terminates the engine
  process, not just its client request. Changing that contract requires separate
  review; this follow-up does not claim request-local recovery.
- `serve_loop` does not reach the CLI post-generation report while running.
  Completed single-slot chat and DECIDE turns now report, and mux chat reports
  at turn completion/cancellation; mux DECIDE reports after its turn. Reports
  stay on stderr, emit only when `Q36_IQ2_VERBOSE` or `Q36_E1_ACCOUNTING`
  requests them, and are explicitly **process-cumulative snapshots**, not
  per-request attribution (especially with concurrent mux slots). The
  isolated mux-cancellation terminal exercised two live-boundary snapshots
  without loading a model; the full server request loop was not exercised.
- The extra verbose-only eligible/ineligible/result/fallback and GQ MoE
  gate/up read counters now avoid atomic updates when verbose is disabled.
  The original E1 phase/output-row ledger is still unconditional and unchanged;
  no overhead measurement or redesign of that ledger is claimed.
  `gq_moe_iq2_gu_matrices_read` counts IQ2-typed gate/up matrices after
  activation use in the GQ MoE path, regardless of whether CPU or Metal
  produced their values. It is **not** a GPU-consumption count and does not
  cover every model path. The duplicate `11e74a5c` heading/intro was removed;
  its single retained section and the original checkpoint preserve the evidence.
- Isolated normal and Metal engine builds linked cleanly. The revised
  pre-submit-fault fixture passed verbose off, verbose+E1 and verbose-only
  arms with identical stdout, including CPU/GPU output parity, four completed
  fallback matrices, two completed GPU matrices and 128 discarded GPU row dots.
  Off emitted no verbose summary and left all new counters zero; verbose-only
  emitted a cumulative snapshot at the explicit fixture report and another
  at the mux-cancellation terminal, without changing the serve wire stdout.
  The phase fixture and CPU OOM/fail-loud fixture passed. This is synthetic
  evidence, not live target-model or independent E1 qualification. Frozen
  binaries, numerical arithmetic and the speculation safety gate remain intact.

#### Numerical/state investigation resumed from `666109ac` (2026-12-04; diagnostic, not qualification)

This continuation returned to the principal numerical/state question after the
diagnostic implementation assignment closed. No target model was loaded or
re-run, no service was interrupted, and no kernel, arithmetic, tolerance, C30d
artifact or speculation safety gate was changed. On entry `feature-IQ2_XXS`
HEAD and remote were both `666109ac`; frozen `c/qwen36` and `c/qwen36.c30d`
still hash to `be461e0d…` and `f98b16a1…`. `ollama ps` showed no loaded model
and only the resident `ollama serve` process; no engine was running.

**Preflight trust boundary resolved.** Source review of `c/tools/c30e_e1_preflight.py`
and `c30e_e1_preflight.md` confirms it is a fail-closed input validator, not a
qualification gate or an authorization to load the target. It checks executable
file shape/location and evidence-directory write/read, and the v2 manifest mode
checks schema, linked source/binary/model/config SHA-256 values, and that each
runtime section carries an author-supplied `passed: true` plus an evidence
path/hash pair. `check_manifest` hashes referenced files but verifies **no
signature, trusted producer, independent-verifier identity or runtime binding**;
its own docstring's phrase "signed qualification evidence manifest" is not
enforced. Therefore a passing preflight authorizes only the existing isolated
experiments (source analysis, isolated builds, deterministic fixtures, static
oracle work). It cannot itself mark E1 qualified. This distinction is now
explicit in the master rather than left as an open boundary.

**Specific approvals required from the user before any target retry:** (1) the
supervised run procedure for a target experiment (the exact fixed-prefix arms,
capture set and no-interruption conditions below) must be reviewed and approved;
the master's earlier "precise resume point" still requires this. (2) An
independent reviewer / trusted evidence authority must be designated; the
master records that this continuation must not self-certify E1. (3) A numerical
acceptance contract for model-state (recurrent/KV magnitudes, not just hashes)
needs explicit approval; no tolerance change is made here. (4) The preflight
trust root must be chosen — either a user-controlled signing/verification path
or a named independent verifier. (5) Any step that loads the target or touches
the running service needs explicit approval; none was taken here.

**Layer-0 gate/up trace and actual-data oracle.** The preserved
`C30E_FIRST_DIVERGENCE` dumps `final-cpu-1.ops` (SHA-256 `9b7c87cb…`) and
`final-metal-1.ops` (`26e51322…`) were parsed read-only. In both, the eight
selected expert IDs, input row, quantized activation codes and all scales are
byte-identical. The gate/up projection is the first differing operation: 3954
of 8192 gate/up lanes differ, first at expert 0 gate lane 4
(`-0.1443991363` CPU vs `-0.1443991661` Metal), maximum absolute difference
`9.536743e-7` (`1.88e-7` normalized by peak). Activation and CPU-down outputs
then differ (`1.19e-7` and `1.12e-8` max absolute respectively).

The target GGUF hash was re-verified (`627e2b05…`). Its `blk.0.ffn_gate_exps.weight`
tensor is `[2048,512,256]` IQ2_XXS; the repo's own `gguf_open` gives absolute
offset `704059168` and `eb_g=270336`, matching an independent header parse. An
engine-kernel check (`check_kernel.c`, private) over those static bytes with the
recorded codes/scales reproduced the recorded CPU gate output **bit-exactly**
(max diff 0), confirming weight addressing and activation representation. A
separate Python double-precision oracle (`actual_oracle.py`, private, canonical
grid/sign tables from `ggml_grids.h`, signed `int8` codes) then compared both
recorded arms to the true value over the **actual** weights and exact recorded
codes/scales for all eight experts: max `|CPU−oracle| = 1.097e-6` (`2.16e-7`
relative) and `|Metal−oracle| = 4.399e-7` (`8.68e-8` relative). The CPU–Metal
gap is fully bracketed by those two rounding distances. This matches the
validated synthetic oracle fixture (`test_c30e_iq2_same_input_oracle.c`: CPU
`2.55e-7`, Metal `8.36e-8` normalized; S=1/S=2 bitwise identical per backend).

**Origin assessment — the observation was questioned before any repair.**
The layer-0 gate/up difference is real but is benign reduction-order rounding,
not an arithmetic defect: both implementations lie within ~2e-7 relative of an
independent double oracle on identical actual inputs, and Metal is the closer
of the two. The structural difference is **invocation/backend selection**:
ordinary `S=1` routed decode invokes the native Metal IQ2 gate/up GEMV, while
default `S>1` verify declines that Metal batch (`COLI_METAL_IQ2_XXS_BATCH` off)
and computes gate/up on CPU (`gq_matmul2_act`); the batched GPU opt-in changes
the divergence location but is not an oracle. The controlled rejection probe
found exact DeltaNet/conv snapshot restoration and unchanged KV prefix length
at its tested depth, with the state mismatch versus ordinary already present
before the swap — so an integration/rollback-swap defect is not indicated for
that case. The material model divergence is therefore consistent with small
benign per-operation rounding being routed through different arithmetic
implementations and amplified by 40 nonlinear layers and top-k routing; it is
not grounded in a wrong IQ2 kernel. No kernel repair or tolerance change is
justified.

**Downstream implications (if the path dependence is confirmed, not a finding
here).** Routed-expert ID sets first differ only after residual differences
amplify (earlier reports: layer 3 to layer 24 depending on run), so routing is
a downstream amplifier, not the origin. Ordinary-path DeltaNet and attention-KV
state hashes later differ, and the controlled rejection showed first-row state
already different before rollback, so state parity is not established. Token
selection flips at the fixed prefix (position 36: ordinary ID 41 vs rejected
ID 44). The existing safety policy of declining Metal speculation when native
IQ2 experts are active resolves the greedy/speculative split; it stays in force
outside isolated diagnostics and was not altered. Numeric state bounds and
other rejection depths remain open; hashes are not numeric distance.

**Prepared bounded target-model experiment (NOT run).** Pending the five
approvals above: one isolated binary, the verified target GGUF and a fixed
prefix JSON holding identical prompt plus continuation IDs; matched `Q36_KV=f16`,
`OMP_NUM_THREADS=1`, cold KV, lookup/MTP off, `Q36_E1_ACCOUNTING=1`, and
C30d-equivalent config. Arms: ordinary single-row decode versus a controlled
two-row verify with rejection at a fixed depth (e.g. 1/2/8), same input and
initial state. Capture per-layer first-row residuals as numeric values, numeric
DeltaNet recurrence/conv and consumed attention-KV state (not just hashes),
top-two logits/margins, routed experts, and the phase-aware E1 ledger
(prefill/decode/verify) including prefill. Do not compare unlike speculative
schedules, do not instrument routing in a way that changes the schedule, do
not load a second model instance, and do not touch the running service. Frozen
artifacts and the safety gate stay unchanged.

**Build fix and validation.** `c/ggml_quants.h` now includes `<stdio.h>`: the
earlier fail-loud allocator diagnostics added `fprintf`/`stderr` to that header
without the declaration, which broke any translation unit including it before
stdio (including the validated oracle fixture). This is a non-arithmetic,
self-containment fix only. After it, the oracle fixture passes with the numbers
above; the normal engine build links; `test_qwen36_phase2_stats` and
`test_c30e_iq2_cpu_oom` pass. E1 remains unqualified; preflight authentication,
independent review, numeric state bounds, other rejection depths and full
target state/token parity remain open. E2 and C31 were not started.

##### Committed reproducibility instruments (research preservation, no new experiment)

The actual-weight oracle and its address/control check are now committed,
sanitized and parameterized under `c/tools/`; they are research instruments,
not new tooling complexity. No model weights, raw dumps, intermediates or
generated binaries are committed — all external inputs are command-line paths.

- `c/tools/c30e_e1_dump_oracle.py` (at initial instrument commit SHA-256
  `378affc2b5ce1e0a53172043a488ad2722106f4542e8ffb15b011c3b3f58fa64`;
  current corrected version is recorded below):
  parses two preserved C30E op dumps, checks matched IDs/input/codes/scales,
  reports gate/up, activation and down differences, then (with `--gguf`)
  parses only the GGUF header, preads one expert's gate matrix, and recomputes
  each IQ2_XXS dot independently in double from `ggml_grids.h` tables, **signed**
  int8 activation codes, reconstructed `d*(0.5+nibble)*0.25` sub-block scales and
  exact activation scales. Dependencies: Python 3 standard library only.
- `c/tools/c30e_e1_kernel_check.c` (at initial instrument commit SHA-256
  `d9936e90fd816cb2751ca5781048e4f1d2872202f470391b8f3ee8d758321e3c`;
  current corrected version is recorded below): uses
  the engine's own `gguf_open`/`gguf_read` to locate and pread the same bytes,
  builds `gq_act` from the recorded signed codes/scales, calls `gq_matmul_act`
  and compares to the recorded output. Dependencies: Apple Silicon build of
  `gguf.h`/`ggml_quants.h` with libomp.

Invocation (preserved evidence, **no full model load** — only the header and one
tensor's bytes are read):

```
python3 c/tools/c30e_e1_dump_oracle.py --cpu DUMP_CPU --metal DUMP_METAL \
  --gguf MODEL.gguf --grids c/ggml_grids.h \
  --tensor blk.0.ffn_gate_exps.weight --hidden 2048 --inter 512 --expert-slot 0

clang -O2 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include \
  -Wno-deprecated-declarations c/tools/c30e_e1_kernel_check.c \
  -o /tmp/c30e_e1_kernel_check -lm -L/opt/homebrew/opt/libomp/lib -lomp
/tmp/c30e_e1_kernel_check DUMP_CPU MODEL.gguf 2048 512 \
  blk.0.ffn_gate_exps.weight 0
```

Omitting `--gguf` runs only the dump-vs-dump comparison. Provenance of the
verified run: GGUF SHA-256
`627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`; grid
header `ggml_grids.h` SHA-256
`e2e05a3635cfa40054484e8e91e19df104c855fc46e1e407567107d4d9fa18c5`; dump
`final-cpu-1.ops` SHA-256
`9b7c87cbe4f2db3ff81aceeee2df800055672be7ce26735e547699b10fdc577c` and
`final-metal-1.ops` SHA-256
`26e51322e53f702364caffe7dce237f9b30adf9bcccd71e7c2d01da6540c7995`.
Expected results, reproduced from those committed tools: matched
IDs/input/codes/scales; gate/up 3954/8192 lanes differ, first lane 4,
max `9.536743e-7` (`1.88e-7` normalized); gate tensor dims `[2048,512,256]`,
type 16, absolute offset `704059168`, `270336` bytes/expert; slot 0 expert 120
`max|cpu-oracle|=1.09658e-6` (`2.16e-7` rel), `max|metal-oracle|=4.39904e-7`
(`8.68e-8` rel), all eight experts `1.09658e-6`/`4.39904e-7`; engine kernel
`max |engine−recorded| = 0` over 512 gate lanes.

Known limitations: both tools target layer 0 gate of one prompt-shape dump
(parameters allow other tensors/layers/slots but the dumps must exist); the
oracle shares the repo's canonical grid/sign tables and does not certify their
external provenance; the Python header parser and the engine's `gguf_open`
independently agree on the offset but neither authenticates the model; the
kernel check confirms addressing and representation, not GPU behaviour; and no
numerical acceptance tolerance or model-state equivalence follows from these
single-operation results. Raw dump intermediates remain private, outside
version control.

#### Authorized E1 continuation from `82f67777` (2026-12-04; bounded diagnostic authorization, no target run)

The user authorized one isolated target instance subject to resource and
preflight checks, explicitly as diagnosis rather than E1 certification. Before
any target launch, the two committed research instruments received only the
requested fail-closed validation corrections:

- The C kernel checker now rejects negative/out-of-range expert IDs, invalid
  dump slot indices, non-finite input/scales/recorded values/kernel results,
  and returns nonzero unless the expected exact CPU reproduction is bit-exact.
- The Python dump/oracle checker rejects invalid dimensions/slots, negative or
  GGUF-out-of-range expert IDs, non-finite dump arrays and non-finite oracle
  outputs. It retains the same signed-int8 decoding, scale reconstruction,
  weight addressing and double-oracle methodology.

Validation used only the preserved evidence; no model load or inference:
the Python instrument again reported 3954/8192 gate/up differences, first lane
4, max `9.53674316e-7`; all-eight-expert oracle distances remained CPU
`1.09658e-6` and Metal `4.39904e-7`. The corrected C check compiled and
reproduced `max |engine - recorded| = 0` over 512 gate lanes. Mutated temporary
copies of the preserved dump were rejected for a negative expert ID, NaN input,
NaN output and non-exact output; a slot `999` was rejected by the Python tool.
The original raw evidence was not modified.

The existing documented preflight was run against the previously isolated
binary `/tmp/qwen36-c30e-05d23ea4` and the evidence directory. Executable shape
and temporary evidence write/read passed, but the preflight correctly returned
exit 1 / `ready=false`: no trusted runtime manifest, source/build binding,
configuration observation, memory/service attestation or state evidence exists.
This validator is not a substitute for the current host-resource gate.

**Stop: host headroom did not justify a fresh target load.** The existing
`ollama serve` process remained running and `ollama ps` showed no loaded model;
no engine was running. The M4 host has 16 GiB physical memory. At the check,
`memory_pressure -Q` reported 56% system-wide free and `vm_stat` showed 8,842
free 16-KiB pages (about 138 MiB immediately free); the target GGUF is
11,819,399,456 bytes (SHA-256
`627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`). The
resident model footprint plus runtime/KV and existing service cannot be safely
bounded within that headroom. Loading would require relying on reclaim/swap and
risk affecting the service/host, contrary to the authorization condition.
Therefore no target process was started, no service was touched, no existing
evidence was overwritten, and no backend-switching/state-capture claims are
added here. This is a resource stop, not a negative numerical result; resume
the already-authorized bounded run only after a fresh resource check establishes
safe headroom, still with one model instance and no concurrent service
interruption.

The run protocol remains: hold prompt and prefix/configuration/state fixed;
compare ordinary decode to controlled verify with backend selection independently
controlled at each compatible execution shape, proving actual dispatch and CPU
result consumption from runtime evidence. Capture first-row residuals, routed
experts, numeric KV/DeltaNet values, rejection restoration and top-two logit
margins. Do not infer execution from environment variables, compare unlike
schedules, alter arithmetic/contracts, or weaken the speculation safety gate.
Independent reproduction/review follows capture; E1 remains unqualified.

Corrected instrument provenance (SHA-256):
`c/tools/c30e_e1_dump_oracle.py`
`569b70fb6986d1ff84c6b0f9368176e96a48d866fa05808b80a549f62ca9dd73`;
`c/tools/c30e_e1_kernel_check.c`
`4171cfed27aaa51a0197b66253d279bca2fed5174a9c439630f3e0afd754d313`.
Frozen binaries remained unchanged:
`c/qwen36` `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`;
`c/qwen36.c30d`
`f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26`.
No E2 or C31 work began.

#### Execution reconciliation from `87fce37e` (2026-12-04; verified against process and tool evidence)

This subsection corrects an inaccurate summary delivered after the prior
continuation. It records only what the retained tool outputs and process state
establish; no experiment was repeated to reconcile the report.

**What actually ran.** After the fresh resource check, several isolated
`qwen36` invocations were attempted. Direct raw-engine launches with
`/tmp/qwen36-c30e-05d23ea4` and `SNAP=<model dir>` loaded the GGUF header and
tokenizer, then exited nonzero on `ref.json: No such file or directory`; no
inference occurred in those attempts. `.venv/bin/coli chat --model <colibri dir>`
then loaded the model successfully (engine log: `resident weights loaded in
1.4s | RSS after load: 1.37 GB`) and started a gateway on `127.0.0.1:8000`. A
`.venv/bin/coli serve --model <colibri dir> --port 8000` launch also loaded
successfully (`resident weights loaded in 1.3s | RSS after load: 1.38 GB`).
These were sequential experimental processes, not a single persistent instance.
The chat invocations used `</dev/null` (or a pipe closed by `head`), so the
interactive chat UI received no user prompt and produced no generated token.
The one `curl POST /v1/chat/completions` that could have generated was moved to
the background and then terminated by `pkill -f "coli serve"` with exit 143
(SIGTERM); it produced no returned body. **No inference result was captured.**

**Process state confirmed (no relaunch).** At reconciliation, `lsof -nP
-iTCP:8000 -sTCP:LISTEN` and `:8001` both returned no listener; `ps -axo ... |
grep -E '[q]wen36|[c]oli (chat|serve|run)'` returned no rows; `ollama serve`
(PID 49444) remained running with no model loaded (`ollama ps` empty). All
experimental processes were terminated; no unrelated service was touched.

**Resource observations (system-wide counters only).** Fresh baseline before
any load: `memory_pressure -Q` 53% free; free 8,402 pages (~131 MiB); inactive
263,746 pages (~4.02 GiB); compressor-occupied 324,753 pages (~4.96 GiB);
swap 1,845.12 MiB used of 3,072 MiB with no new pageouts/swapins in a short
sample. After the first successful `coli chat` load: 48% free, free 97,167
pages, compressor-occupied 360,613 pages, swap unchanged. After the
`--ngen 1 </dev/null` invocation (no prompt): 45% free, free 177,630 pages,
compressor-occupied 385,134 pages, swap unchanged. After the final probe: 48%
free, free 150,896 pages, compressor-occupied 363,177 pages, swap unchanged
(1,845.12 MiB used; pageouts 2,067,214, swapins 48,807,564, swapouts 59,182,022
— unchanged across the session). These free-page swings are dominated by
file-backed cache reclamation, not by a measured model working set.

**RSS distinctions.** Only the engine's own load-time self-report is available:
1.37 GB and 1.38 GB "RSS after load" from the two successful load logs. This is
initialization RSS, not peak working-set residency. No post-inference process
RSS was measured (no `ps` sample was taken while a generated token ran), and no
peak working-set, page-fault or pressure telemetry was captured. The lower
initialization RSS relative to the 11.82 GB GGUF is **not attributed here
exclusively to MoE sparsity**: the engine also logs that expert weights remain
in native GGUF blocks on disk and that only eight cache slots/layer are
allocated, but no instrument isolated which mechanism produced the observed
load-time RSS.

**Controlled comparison: did not occur.** No matched-prefix ordinary/speculative
run was configured or executed. No backend selection was independently
controlled, no first-row residuals, routed experts, numeric KV/DeltaNet values,
rejection restoration or logit margins were captured. No ordinary/speculative
result is claimed. Preflight still returned `ready=false` (qualification
validator), and instrument validation against preserved dumps remains the only
new evidence in this continuation (C exact reproduction `max |engine -
recorded| = 0`; Python oracle distances CPU `1.09658e-6`, Metal `4.39904e-7`).

**Commit state.** Instrument corrections and the prior continuation record were
committed as `87fce37e68ccc2c4020102da3ec55e56cc2be4a9` and pushed to
`fork/feature-IQ2_XXS`; local and remote were synchronized (`0/0`) at
reconciliation. This reconciliation is committed separately on top of that
hash; only pre-existing untracked artifacts remain outside version control.
It records verified observations only; E1 remains unqualified and no E2 or
C31 work began.

#### Minimal inference probe and bounded comparison from `bd58cce2` (2026-12-04)

A minimal end-to-end inference probe was defined with seven machine-verifiable
criteria **before** execution and run under a dedicated `coli serve --port
8123`. Criteria: frozen engine hash/config, successful initialization, explicit
non-empty request, valid response with a generated token, captured request/
response/exit/execution evidence, resource measurements before/during/after,
and confirmed targeted cleanup. Results (durable evidence under
`/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/opencode/
c30e-e1-probe-20261204/`):

- Engine `c/qwen36` SHA-256 `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`;
  effective `cache=8/layer bits=4 ctx=512`, `OMP_NUM_THREADS=1`, `Q36_KV=f16`.
- Initialization logged `resident weights loaded in … | RSS after load:`;
  `GET /health` returned 200. This is initialization RSS, not a peak.
- Explicit POST with a non-empty prompt returned HTTP 200, content `pong`,
  `completion_tokens=1`; full request/response and HTTP/exit metadata written.
- Resource counters: 34% free before inference, sampled during (34→36→33→43%),
  45% after; the engine child process RSS was sampled during inference and grew
  from ~1.09 GB to ~4.29 GB. Swap rose from 1,870.25 MiB to 2,429.94 MiB across
  the probe (~560 MiB), correcting the earlier "no swap increase" statement.
- Cleanup via `coli stop --port 8123` (pidfile + port-matched cmdline/environ;
  no broad process kill): exit 0, no listener, no stale process, Ollama
  PID 49444 alive with `ollama ps` empty.
- One criterion initially failed because the harness treated the `ollama ps`
  header row as a loaded model. The bug was diagnosed without a re-run; C7 was
  re-evaluated from the durable cleanup evidence and live process state. All
  seven criteria then passed (`probe-result.json`; original preserved as
  `probe-result-v1.json`). No inference was repeated to produce that result.

**Bounded matched-prefix comparison (admitted, then resource-stopped).** A
comparison plan with pre-defined admission and stop conditions was executed
with the isolated instrumented `qwen36-trace-v16` (SHA-256
`157916f9d222201b92a4df1db09d63cb3f6207de060828ff900637deca19c95d`, source
`50145db7…`, backend `a828429d…` per the private manifest), one binary and one
model instance at a time, sequential arms, `PPL=1`, matched `prefix36.json`
(SHA-256 `6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d`),
`Q36_KV=f16`, `OMP_NUM_THREADS=1`, lookup/MTP off, `Q36_E1_ACCOUNTING=1`.

- Admission passed (59% free, 2,429.94 MiB swap, no experimental process).
- `cpu-ordinary` completed: exit 0, 13.13 s; engine self-reported
  `RSS after load: 1.32 GB` and `PEAK RSS: 4.45 GB`; E1 accounting 2,688
  operations / 0 invalid with CPU-only dot units; `TF-NLL 0.578731` over 30
  tokens. Numeric token, layer-first-row, operation and router dumps plus
  state hashes were captured; swap stayed at 2,429.94 MiB during the arm.
- `metal-ordinary` was **stopped by a pre-defined stop condition**: free fell
  38%→31% and swap surged 2,429.94→3,090.19 MiB in about two seconds, crossing
  the 2,900 MiB threshold. The harness terminated only that arm's recorded PID
  (`exit=-15`, SIGTERM) and aborted remaining arms; partial layer/router data
  was preserved, no token/operation/state dump completed. macOS grew the swap
  file from 3 GiB to 4 GiB in response; measured free memory later recovered
  to 53%, no stale experimental process remained, Ollama was untouched.
- `cpu-reject` and `metal-reject` did not run. **No paired CPU/Metal or
  ordinary/reject comparison was completed, and no backend, state or token
  conclusion is claimed.** The admission gate now fails (swap 3,090 MiB >
  2,600 MiB), so no retry was made.

**Instrumentation limit recorded.** Available binaries capture numeric top-two
logits/margins, per-layer first-row residuals, operation dumps and routed
experts, but `C30E_STATE_TRACE` emits 64-bit byte hashes of DeltaNet
recurrence/conv and consumed KV rows, **not numeric values**. No available
binary can produce the numeric state comparison in the original plan. This is
a capability gap, not a negative state result. The frozen `c/qwen36` has no
backend-control, verify-control or trace hooks; those exist only in private
`C30E_FIRST_DIVERGENCE` builds. The production speculation safety gate, frozen
artifacts and arithmetic contracts were not modified. E1 remains unqualified;
independent review is still required; no E2 or C31 work began.

#### Metal memory-pressure investigation and bounded fixtures (from `e6b082ad`, 2026-12-04)

**Source separation (no model run).** Five mechanisms were separated by reading
the current source; none was changed:

1. **Initialization** — `coli_metal_init()` (`backend_metal.mm:1303-1421`) creates
   the device, one command queue, the compute pipelines, and two small constant
   buffers (`g_iq2_grid`, `g_iq2_signs`), plus an optional `MTLResidencySet`.
   These are bounded fixed costs, not a multi-gigabyte allocation.
2. **Zero-copy registration** — `q36_iq2_zc_register()`
   (`qwen36.c:4828-4919`) builds page-aligned ranges over the already
   file-mapped gate/up tensors and calls `coli_metal_register_ranges()`. It
   performs **no host allocation or copy** on this path; the engine merely
   reports the interval count and bytes (`78` intervals, `5149.22 MiB` in the
   stopped Metal arm). The copied-slot path `q36_iq2_gq_alloc()`
   (`qwen36.c:449-462`, used when `Q36_GQ_ZC=0`) is different: it does
   `posix_memalign` + `memset` + register, so it *does* allocate host pages.
3. **Backend registration** — `coli_metal_register_ranges()`
   (`backend_metal.mm:1464-1484`) validates and publishes
   `newBufferWithBytesNoCopy` slabs over the caller's mapping. `stage_registration()`
   checks alignment, `maxBufferLength` and overlap; duplicate ranges are
   idempotent. It allocates no scratch and does not itself fault pages in.
4. **Physical page residency** — the wrapped file pages become physically
   resident when the GPU actually reads them (the mapping uses `MADV_RANDOM`).
   This is the plausible route by which a 5 GiB registered range raises memory
   pressure, but it is distinct from metadata registration.
5. **Actual dispatch scratch** — kernels allocate transient Managed/shared
   buffers per call (`cpubuf()` at `backend_metal.mm:3046-3052`, `coli_metal_add()`
   at `3077-3098`, matmul/MoE/attention buffers at `1743-1744`, `2345-2349`,
   `3001-3004` and others). These are real physical pages during execution.

`coli_metal_mem_info()` (`backend_metal.mm:1697-1706`) reports only
`[g_dev currentAllocatedSize]` and `recommendedMaxWorkingSetSize`: **not** host
RSS or swap, and it returns 0 after shutdown (so post-shutdown lines in a log
carry the last live value, not a post-shutdown measurement).

**Timing evidence against the registration hypothesis.** In the stopped
`metal-ordinary` log, `IQ2 expert zero-copy registered: 78 interval(s),
5149.22 MiB` and `RSS after load: 1.64 GB` both appear before `resident weights
loaded in 3.1s`. The sampler recorded swap flat at `2429.94 MiB` at t=0,1,2,3 s
while free% fell 50→38%; swap then jumped to `2609.38 MiB` at t=4.1 s and
`3090.19 MiB` at t=5.1 s, i.e. **after** init and registration, during
execution. The `cpu-ordinary` arm had `registration_state=0`, peaked at
`4.45 GB` RSS and never swapped. Registration metadata is therefore **not
temporally correlated** with the surge; page-in of registered ranges during GPU
reads and per-dispatch scratch remain the live hypotheses. Causation is not
claimed: no full-target rerun was performed.

**Bounded fixture results (no model load).** `c/tests/c30e_e1_resource_phases.c`
exercises the real backend API in one small process; `c/tools/c30e_e1_resource_runner.py`
samples system free%/swap at every phase boundary and records provenance.

- `fixture-v3` (cpu 4 MiB, map 8 MiB untouched, 262144 elems × 4 iters):
  CPU baseline RSS 5.67→9.88 MB, GPU 0; Metal init RSS 9.88→17.84 MB, GPU used
  0→475136 B; registration RSS +16 KB but GPU used →8,863,744 B; dispatch RSS
  →22.79 MB, GPU →9,125,888 B; teardown RSS →22.77 MB. Swap unchanged at
  3050.19 MiB.
- `fixture-touch-v1` (map 32 MiB **touched**, 524288 elems × 8 iters):
  registration RSS 17.81→51.36 MB (+33.55 MB) and GPU 475136→34,029,568 B;
  dispatch RSS →60.49 MB; teardown RSS →26.89 MB. Swap unchanged.
- Interpretation: no-copy registration inflates Metal's `currentAllocatedSize`
  by roughly the mapped length even when pages are untouched, while host RSS
  grows mainly when those pages are faulted in; the small dispatch adds a modest
  transient increment. All are bounded and none induced swap. This does **not**
  reproduce or explain the 5 GiB full-model surge; it only separates the
  mechanisms and provides a reusable independent test. `fixture-v1` (build
  failure) and `fixture-v2` (harness dropped trailing phase lines) are preserved
  but superseded and are not used as evidence.

**Numeric gap closed in source, validated on fixtures.** `c30e_state_trace()`
now also writes a separate `C30E_STATE_NUMERIC` file with capped float samples
(`rec`, `conv`, last-token `kvK`/`kvV`, cap 64 per layer/kind) at the existing
checkpoints; the hash trace is byte-for-byte unchanged. The new tool
`c/tools/c30e_e1_state_compare.py` reports per-checkpoint differences and
missing pairs without changing any tolerance. `c/tools/c30e_e1_numeric_fixture_runner.py`
built and ran `c/tests/c30e_e1_numeric_state_fixture.c` on a synthetic two-layer
Model: hash trace 3 lines, numeric trace 5 lines, `n=8` capped, all values
finite, expected kinds present, self-comparison exact (`VALID=True`). The
private `qwen36-trace-v16` predates this instrumentation, so no historical
numeric CPU/Metal comparison exists yet; a gated rebuild is required.

**Preservation.** The probe, comparison, numeric and resource harnesses and
reproducibility instructions are now versioned under `c/tools/` and
`docs/experiments/C30E_E1_REPRODUCIBILITY.md`, with parameterized paths. Raw
evidence was copied from `/private/var/folders/.../T/opencode/` to the durable,
non-Git root `/Users/creemac/colibri/c30e-e1-evidence` (including the hash-verified
`qwen36-trace-v16` and `prefix36.json`). No model was reloaded, no
experimental process remains, and Ollama was untouched. Registration policy,
paging strategy, arithmetic, acceptance tolerances and the speculation safety
gate were not changed. E1 remains unqualified; independent reproduction and
review are still required; no E2 or C31 work began.

**Checkpoint verification from `d4ff3d66` (2026-12-04).** The four C30e E1 items
above are already committed in `6847c627`; that commit is an ancestor of
`d4ff3d66`, whose only change is the preservation of planning documents. The
experimental baseline remains `e6b082ad`, and `git diff e6b082ad..6847c627` shows
no change to `backend_metal.mm`/`.h` — registration policy, residency behaviour,
arithmetic, tolerances and the speculation safety gate are untouched. Both
bounded fixtures were re-run at this checkpoint, with no model loaded:

- `resource-phases/resume-v1` (untouched 8 MiB map): RSS 9.88 MB after CPU
  baseline, 17.91 MB after Metal init, 17.92 MB after registration (GPU
  accounting 475136→8,863,744 B, i.e. the mapped length without host faults),
  22.84 MB after dispatch; swap stayed 2,866.19 MiB and free 62%. Admission was
  62% free / 2,866.19 MiB swap, below the full-target 2,600 MiB gate but inside
  the bounded-fixture 3,400 MiB gate; no stop condition fired.
- `numeric-fixtures/numeric-resume-v1` (`n=8`, layers 0,1): hash lines 3,
  numeric lines 5, `pairs=4 exact=4 missing=0`, `VALID=True`.

Frozen hashes were re-verified: `c/qwen36`
`be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`,
`qwen36-trace-v16` `157916f9d222201b92a4df1db09d63cb3f6207de060828ff900637deca19c95d`,
`prefix36.json` `6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d`.
No experimental process or listener remains; Ollama (PID 49444) is alive with no
model loaded. No full-target run was attempted and no causal or qualification
conclusion is added. E1 remains unqualified; independent review is required.

**Independent-review corrections (2026-12-04).** Three focused gaps were closed;
no backend source, arithmetic, registration/paging policy, tolerance or
speculation safety gate was changed.

1. *Registered weight read.* `c/tests/c30e_e1_resource_phases.c` now writes a
   bounded synthetic IQ2_XXS weight row to the backing file before `mmap`, so
   registration metadata cannot fault it in, then reads it through the existing
   `coli_metal_iq2_xxs_gemv` with `tp=NULL` (no weight copy). The first dispatch
   covers first page access plus scratch; the repeat covers sustained dispatch.
   `resource-phases/registered-v4` (8 MiB untouched mapping, free 60%, swap
   2,858.19 MiB) reports registration RSS +16 KB and Metal accounting
   475,136→8,863,744 B, then both dispatches `ok=1 registered=1 in_range=1
   finite=1 nonzero=1`, CPU-reference `cpu_abs_diff=7.62939453e-06`, swap
   unchanged, `VALIDATION valid=True`. RSS snapshots also include allocator
   effects, so they are not attributed as a pure page-in measurement. The
   failed `registered-v1` (wrong support predicate) is preserved; it is not
   evidence. This confirms a real kernel read of registered mapped weights,
   not merely a separately allocated vector add; it still does not reproduce or
   explain the full-model surge.
2. *Numeric state validation.* `c30e_e1_state_compare.py` now detects duplicate
   headers/rows, malformed or non-finite values, value-count errors, missing
   rows/headers, `rows`/`kv_len`/`prefix_len` mismatches, and speculative
   rollback semantics (`before_settle_first_row_kv` vs `controlled_reject`
   lengths; `controlled_accept` consumes one more row). The fixture runner
   asserts exact expected samples (rec 1..8, conv 100..107, kvK 30..33,
   kvV 1030..1033) and ran nine controls in
   `numeric-fixtures/numeric-controls-v2`: all detected, `VALID=True`. The
   earlier seven-control `numeric-controls-v1` is preserved but superseded.
   Hash output and numerical contracts are unchanged.
3. *Comparison harness.* `c30e_e1_compare.py` requires a fresh `--run-id`,
   refuses an existing evidence directory, records a manifest and full
   provenance, always sets and records `COLI_METAL_IQ2_XXS_BATCH` (and
   `Q36_IQ2_VERBOSE`), and classifies each arm as `completed`, `failed`,
   `resource_aborted`, `backend_unverified` or `incomplete`. A Metal arm is
   completed only when the engine log confirms `backend_initialized=1` and
   confirmed/general GPU work; arm names are never taken as backend proof.
   `c/tests/c30e_e1_compare_harness_test.py` passed five bounded stub tests
   covering admission blocking without launch, evidence isolation, explicit
   batch/environment control and backend evidence, failed-arm classification,
   and resource abort with termination of only the harness-owned PID. A real
   provenance-only invocation refused launch because swap was 2,834.19 MiB
   (>2,600 MiB). No model was loaded.

All raw outputs remain under the non-Git `/Users/creemac/colibri/c30e-e1-evidence`.
No experimental process remains; Ollama is untouched. E1 remains unqualified;
independent reproduction and review are still required. No E2, C31 or Hy4 work
began.

**Prior integration review corrections.** The full procedure was not executed,
but an unintended CPU-only full-target arm was launched during validation, as
recorded in the deviation below. The former coverage and procedure descriptions
are superseded by the focused corrections and commands below.

1. *Expected numeric coverage.* `c30e_e1_state_compare.py` accepts
   `--expect-coverage <json>` and checks each trace independently for required
   checkpoints, minimum records and distinct kinds per checkpoint, and forbidden
   events. Two traces that omit the same checkpoint or the same records now both
   fail. `c30e_e1_compare.py` derives the per-arm contract from the frozen
   prefix (the former 31-position inventory was incorrect; see below) and, for reject arms,
   requires `before_settle_first_row_kv` and `controlled_reject` at
   `C30E_VERIFY_AT=34` while forbidding `controlled_accept`; ordinary arms forbid
   all three speculative checkpoints. `numeric-fixtures/numeric-controls-v3`
   passed 11/11 controls, including paired `both_missing_checkpoint` and
   `both_missing_records` cases. Eleven stub harness tests passed, including
   complete-coverage acceptance and incomplete-coverage rejection.
2. *Production logging contract.* No genuine preserved `[qwen36 iq2]` verbose
   report was found in the searched `.log` files, so the search was stopped.
   `c/tests/c30e_e1_report_fixture.c` instead includes the production
   `qwen36.c` under `COLI_METAL`/`C30E_FIRST_DIVERGENCE`, sets deterministic
   counters and calls the real `q36_e1_iq2_report()`. Its genuine output is
   parsed by the production `backend_evidence()`/`verify_backend()`.
   `report-fixtures/report-contract-v3` passed all four modes
   (`ordinary`, `reject`, `bad`, `bad-accounting`) with zero failed checks: the
   verbose field layout (`eligible_matrices` after `registration_state`),
   per-phase GPU/CPU/discarded accounting, and invalid/discarded detection. This is
   **fixture-qualified logging evidence only**; it is not full-model runtime
   evidence and does not establish what any full-target arm actually did.
   Genuine preserved accounting lines (for example
   `first-divergence/v10-metal-reject.log`) were also parsed directly.
3. *Next full-target procedure* is recorded under "Next full-target diagnostic
   (prepared, NOT authorized to execute)" below. The deviation below is preserved.

The registered-weight fixture's 132-byte read establishes execution-path
feasibility only, not large-scale physical residency. E1 remains unqualified.

#### Superseded full-target procedure

The earlier outline was inconsistent about batch and checkpoint assertions and
is superseded by the corrected procedure below. Its original text remains in
Git history.

**Deviation during final validation (recorded, not repeated).** An invocation
intended as an admission-only check was allowed to launch because admission was
open (free 74%, swap 1,130.25 MiB). It ran **one arm only**,
`cpu-ordinary` of `final-admission-check`, with the OLD private
`qwen36-trace-v16` (provenance hash still as recorded), `--batch 0`, no
`--numeric-trace`, 11.13 s runtime, exit 0, cleanup clean. Genuine accounting
was `operations=2688 invalid=0`, prefill `GPU:0/CPU:2555904/DISCARDED_GPU:0`,
decode `GPU:0/CPU:9265152/DISCARDED_GPU:0`, registration intervals 0; the
expected CPU-only backend checks passed. This is diagnostic evidence only: a
single CPU arm with the pre-numeric binary, not a qualified CPU/Metal
comparison, and it supplies no numeric state evidence. No further full-target
run was attempted after this was recognized. The evidence directory is
preserved under `probe-20261204/comparison/final-admission-check`.

The prepared full-target procedure above has otherwise **not** been executed.
E1 remains unqualified.

#### Focused corrections and next diagnostic (prepared, NOT authorized)

Execution now requires `--execute`; the default and `--check-only` never launch
an engine, even when admission is open. A bounded test mocks `Popen` to fail
on any launch and confirms both non-execution modes under open admission.
`--check-only` checks provenance and resource admission, not authorization or
future readiness; repeat all checks immediately before an authorized run.
Bounded validation passed 15 harness tests, including open-admission
non-launch, exact-coverage and phase/registration negatives. The production
reporting fixture `report-contract-authorization-review-v1` passed all four
counter modes; it remains fixture evidence, not full-model evidence.

For the frozen prefix (`np=8`, `nfull=38`), `tf_nll` runs the initial prefill
at position 0 then feeds positions 8 through 36; it scores position 37 and
breaks before feeding it. Thus exactly **30** forward checkpoints are expected.
At each checkpoint the selected model's layers 0 and 1 are DeltaNet and layer
3 is attention: exactly `(0,rec)`, `(0,conv)`, `(1,rec)`, `(1,conv)`,
`(3,kvK)`, `(3,kvV)`, each with four values. Reject
arms additionally require those exact records at `before_settle_first_row_kv`
and `controlled_reject`, position 34. Unexpected checkpoints, missing or
extra records, and incorrect lengths fail coverage independently for each trace.
This model-specific profile must not be generalized to other architectures.

The intended comparison selects `--batch 1`: Metal prefill, decode and verify
each require consumed GPU work, although mixed CPU fallback is reported. CPU
arms require CPU work with zero GPU in each intended phase. The harness also
requires zero invalid operations, no discarded GPU work, `pending_cpu=0`,
and registered Metal state, positive registration intervals and bytes, and
zero registration failures; CPU arms require disabled registration and zero
intervals/bytes. An ordinary arm must not report verify work. For `--batch 0`,
prefill and verify require accounted work but not GPU work; decode still
requires GPU work. These are IQ2 accounting assertions, not proof that every
operation in the full model ran on the designated backend.
The harness records `PPL=1`, `OMP_NUM_THREADS=1`, `Q36_KV=f16`,
`COLI_LOOKUP=0`, `Q36_MTP=0`, `Q36_E1_ACCOUNTING=1`,
`Q36_IQ2_VERBOSE=1`, `COLI_PROMPT_CACHE=0`, the per-arm Metal and registration
switches, batch, `C30E_STATE_LAYERS=0,1,3` and `C30E_STATE_NUMERIC_N=4`.
It clears inherited verify/accept/force-CPU and trace-filter controls; only
reject arms set `C30E_VERIFY_AT=34`. Inspect the manifest and effective
environment before interpreting results.

**Commands below are preparation only; do not execute without separate
authorization.** Run from the repository root. Use a new private build
directory and run IDs, preserving all prior evidence. The build does not load
weights, but the last command explicitly authorizes full-target execution.

```sh
E="$PWD/../c30e-e1-evidence"
B="$E/first-divergence/<fresh-build-id>"
mkdir "$B"
git rev-parse HEAD > "$B/git-head.txt"
git status --short > "$B/git-status.txt"
clang --version > "$B/clang-version.txt"
shasum -a 256 c/qwen36.c c/qwen36_qpack.c c/qpack.c c/backend_metal.mm c/backend_metal.h c/c30e_e1_iq2_accounting.h > "$B/source-sha256.txt"
clang++ -x objective-c++ -std=gnu++17 -fobjc-arc -O3 -c c/backend_metal.mm -o "$B/backend.o"
clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include -DCOLI_METAL -DQWEN36_QPACK -c c/qwen36_qpack.c -o "$B/qwen36_qpack.o"
clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include -DCOLI_METAL -DQWEN36_QPACK -c c/qpack.c -o "$B/qpack.o"
clang -O3 -Xclang -fopenmp -I/opt/homebrew/opt/libomp/include -DCOLI_METAL -DQWEN36_QPACK -DC30E_FIRST_DIVERGENCE c/qwen36.c "$B/qwen36_qpack.o" "$B/qpack.o" "$B/backend.o" -o "$B/qwen36-trace" -lm -L/opt/homebrew/opt/libomp/lib -lomp -framework Accelerate -framework Metal -framework Foundation -lc++
shasum -a 256 "$B/backend.o" "$B/qwen36_qpack.o" "$B/qpack.o" "$B/qwen36-trace" "$E/first-divergence/prefix36.json" c/qwen36 > "$B/artifact-sha256.txt"
BIN_SHA=$(shasum -a 256 "$B/qwen36-trace" | awk '{print $1}')
PREFIX_SHA=6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d

# Safe admission/provenance check: no engine launch, even if admission is open.
python3 c/tools/c30e_e1_compare.py --check-only --run-id <fresh-check-id> --binary "$B/qwen36-trace" --binary-sha "$BIN_SHA" --prefix "$E/first-divergence/prefix36.json" --prefix-sha "$PREFIX_SHA" --batch 1 --numeric-trace

# ONLY after independent review and explicit authorization, with a new run ID:
python3 c/tools/c30e_e1_compare.py --execute --run-id <fresh-execution-id> --binary "$B/qwen36-trace" --binary-sha "$BIN_SHA" --prefix "$E/first-divergence/prefix36.json" --prefix-sha "$PREFIX_SHA" --arms cpu-ordinary,metal-ordinary,cpu-reject,metal-reject --batch 1 --numeric-trace --timeout 120
```

Before authorization and immediately before execution independently confirm
free >=40%, swap <=2600 MiB, no experimental process or listener, Ollama healthy
with no loaded model, source/build provenance and service health. A check-only
success is not a reservation. Stop at free <20%, swap >2900 MiB or >120 seconds,
terminate only the owned PID, abort remaining arms, and reapply admission between
arms. Require all trace files, exact per-arm coverage and successful cleanup;
retain manifests, hashes, logs and raw traces outside Git. Never infer parity or
qualification from a completed diagnostic. E1 remains unqualified.

#### Authorized four-arm diagnostic — completed, not qualification

The user authorized exactly one sequence following the `898c17f1` review.
The only profile change, committed as `53ee8c21`, adds layer 3 `kvK`/`kvV`
to the layer 0/1 DeltaNet samples. The actual target snapshot `config.json`
identifies zero-based layer 3 as `full_attention`, with head dimension 256
and `full_attention_interval=4`; the snapshot's config SHA-256 is
`264950fd24740fe57bf451737bf31bf423210a9d8d9949718b2289ecc3016096`.
All 15 bounded harness tests passed, including the added KV identity negative.
The gated build is isolated under `first-divergence/gated-kv-profile-20261204-v1`;
source, object, compiler, git status and build log are preserved there.
Its binary SHA-256 is
`5ff330593bd794dc3449f55d53b1424f06036e532ed4ad09b0591a9e6c839820`.
The target GGUF SHA-256 was verified as
`627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`,
the prefix as `6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d`,
and frozen `c/qwen36` as
`be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91`.
The old private binary was not used or replaced.

The explicit `kv-profile-check-20261204-v1` check-only invocation admitted at
72% free, swap 1,106.25 MiB, no stale process and launched nothing. Independent
checks found no competing model workload or listener, Ollama healthy with no
model, and no inherited `C30E_`, `Q36_`, `COLI_`, `PPL`, `OMP_`, `SNAP`,
or relevant legacy controls. A single `--execute --batch 1 --numeric-trace`
sequence `kv-profile-sequence-20261204-v1` then ran all four arms, with the
manifest and effective per-arm environment preserved. No retries or policy,
arithmetic, tolerance or safety-gate changes occurred.

| Arm | Elapsed | IQ2 consumed prefill GPU/CPU | decode GPU/CPU | verify GPU/CPU | Min sampled free | Max sampled swap MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU ordinary | 11.18 s | 0 / 2,555,904 | 0 / 9,265,152 | not intended | 61% | 1,106.25 |
| Metal ordinary | 18.26 s | 2,555,904 / 0 | 9,265,152 / 0 | not intended | 26% | 1,106.25 |
| CPU reject | 11.20 s | 0 / 2,555,904 | 0 / 8,945,664 | 0 / 638,976 | 48% | 1,106.25 |
| Metal reject | 19.30 s | 2,555,904 / 0 | 8,945,664 / 0 | 638,976 / 0 | 25% | 1,341.12 |

All arms exited 0 with phase-specific backend checks and exact per-arm numeric
coverage passing. Accounting `invalid=0`, `pending_cpu=0`, discarded GPU work
zero; Metal registration reported 78 intervals. The observed Metal minima
were close to, but did not cross, the 20% stop boundary at the sampling
frequency; the figures are samples, not guarantees about intermediate values.
No arm was resource-stopped, admission passed between arms, and no remaining
arm was skipped. Cleanup reported no stale experimental process and no loaded
Ollama model.

For logically matched ordinary versus settled reject comparisons, use the
ordinary `forward` checkpoint at position 34 against `controlled_reject` at
34, not against the S=2 verify `forward` state. All other ordinary forward
positions are paired with their corresponding reject-path forward positions.
Detailed reports, derived traces and their selection method are under the run's
`analysis/`; raw files are unmodified.

* CPU ordinary versus Metal ordinary: 133/180 sampled numeric records exact,
  zero missing and logically matched headers. First sampled numerical difference
  is position 8, layer 1 recurrence, max absolute difference `4.7e-10`;
  the largest sampled difference is layer 3 KV key at position 20,
  `0.18945312`. The first layer-3 KV value difference is also at position 20,
  max `0.0882568354`. These are four-value samples, not norms over full state.
* CPU reject versus Metal reject: full same-path comparison has 143/192 sampled
  records exact, with no missing records or structural issues. The settled
  comparison has the same 133/180 exact result as ordinary across backends.
* Within each backend, ordinary versus settled reject has 180/180 sampled
  records exactly equal, and the matching 30 checkpoints' 40-layer hash rows
  have zero mismatches. Across CPU versus Metal, 1,157 layer hash rows differ
  over those checkpoints; the first is position 0, layer 1. Hash comparison
  detects differences but does not quantify them or establish their cause.

These are diagnostic observations only: numerical divergence and backend-path
differences are established for this execution, but the causal mechanism remains
unresolved. Exact hashes and bounded numerical samples do not establish full-state
equivalence; E1 remains unqualified. No E2, C31 or Hy4 implementation began.

#### Offline review of the authorized four-arm diagnostic

This review reads only preserved trace and log files. No model was loaded,
experiment repeated, production code changed, tolerance adjusted, or speculation
safety gate removed. Reproduce all six arm-pair comparisons, including
historical evidence, with the parameterized script:

```sh
python3 c/tools/c30e_e1_offline_analysis.py \
  --run-dir /path/to/kv-profile-sequence-20261204-v1 \
  --historical-dir /path/to/first-divergence \
  --out /new/private/path/offline-review.json
```

The script checks every available run-file hash against the recorded manifest
before analysis, hashes itself, parses all 30 layer frames and 1,480 logical
router rows per arm, and retains full pairwise results outside Git. `S=8`
prefill layer frames show **row zero**, not the final prompt row; `S=2` verify
frames likewise show row zero. Router rows are keyed by `kv_len + row` and
layer; verify's discarded second row is excluded and the later ordinary row is
retained. For numeric state, controlled rejection at 34 replaces the S=2
forward state at 34. Top-logit comparisons match token IDs, not ranks: only
IDs appearing in both recorded top-two lists can be directly compared. Full
vocabulary logits are not present. The final private report is
`analysis/offline-review-v4.json` (earlier intermediate reports are preserved
but superseded), SHA-256
`b6d3892e5ddaa8a239834d97b3d6f486a53ac16db474a6bf3a39f2edefcbd2e2`;
the script SHA-256 is
`b26936622b85dde71340318177f1a8bf9c80772e8e49f4270d00f1ee351f0fa8`.
Four bounded synthetic selection tests passed.

**First observed arithmetic and propagation.** On CPU versus Metal ordinary,
the first recorded layer-frame difference is prefill position 0, row 0,
layer 0 **post-MoE**, max `1.4901161e-8`; layer 0 sublayer output and the
post-sublayer residual are identical. In that same frame, post-MoE maxima
are `2.3841858e-7` at layer 3, `0.00655079` at layer 32 and `0.399168`
at layer 39; the maximum over all 120 stages is `0.423498`. At position 8
the first difference is again layer 0 post-MoE (`3.72529e-9`) and the
frame maximum is `0.220280`; at position 20 it reaches `1.037875`.
These measurements show progression, not a causal intervention proving
which difference drives a later one.

The preserved layer-0 operation dump has **no position field and is opened
with `wb` on every qualifying call**. It therefore records the final qualifying
invocation, not necessarily the earliest prefill operation. In this captured
operation, expert IDs, float input row, quantized input codes and scales are
identical; CPU/Metal gate/up values differ in 4,040/8,192 lanes, first at
index 6, max `9.5367432e-7`. Activation differs in 2,195/4,096 lanes,
max `1.1920929e-7`, and down output in 14,107/16,384 lanes, max
`9.3132257e-9`. This independently supports small implementation-dependent
arithmetic differences for the recorded invocation, but cannot by itself
attribute the *earliest prefill* residual discrepancy to that operation.
The earlier separate integer oracle applies to its own preserved dump, not
automatically to this new invocation or to model-level acceptability.

**Routing and state.** Across CPU/Metal ordinary, all 1,480 logical routed
rows pair; 1,061 differ in expert ordering, 562 in the selected *set*, and
1,443 have at least one shared expert weight differing. At prefill row 0 the
first order-only difference is layer 32; the first selected-set difference
is layer 37 (CPU selects expert 145 where Metal selects 165). Thus discrete
route changes appear after earlier continuous differences in this row; their
presence is not proof that they are the sole amplifier. Numeric state samples
first differ at forward position 8, layer 1 recurrence (`4.7e-10`); layer 3
sampled KV K and V first differ at position 20, maxima `0.18945312` and
`0.0882568354` respectively. Hash traces first differ earlier, after prefill
at position 0 layer 1, but cannot quantify the values. No full recurrent or
KV numerical state is captured.

**Outputs and within-backend rollback.** CPU ordinary and CPU reject have
identical all 30 token records, selected expert IDs/weights, all 30 first-row
layer frames, and settled sampled numeric records; the same holds for the
two Metal arms. Prior settled hash comparison found all 40 layer hash rows
equal at all 30 logical checkpoints within each backend. This is strong
evidence for this position-34 one-row rejection, not proof for other depths
or full-state equality.

CPU versus Metal changes the top-ranked ID at two of 30 matched scored
positions, 16 and 36, and every recorded top-two record differs in at least
one field. At position 16 CPU ranks 16 above 17, margin `0.154590607`;
Metal ranks 17 above 19, margin `0.15281105`. The trace does not contain
Metal's logit for CPU's ID 16, so its matched-ID difference is unavailable.
At position 36 both top-two sets are {41,44}: CPU ranks 41 above 44 by
`0.0735464096`, Metal ranks 44 above 41 by `0.0162992477`; Metal minus
CPU logits are `-0.5045691` for 41 and `-0.4147233` for 44. CPU arms
report teacher-forced NLL `0.578731` (PPL `1.7838`), Metal arms `0.590812`
(PPL `1.8055`), each over the same 30 tokens. These are material observed
output differences on this prefix; teacher forcing does not establish what
would happen after a free-generation split.

**Backend-switching hypothesis.** In this sequence batch was explicitly on:
the Metal accounting records consumed GPU IQ2 work in prefill, ordinary decode
and verify, with zero IQ2 CPU rows, invalid operations or discarded GPU rows.
The historical batch-off v10 reject report instead has verify
`GPU:372736/CPU:282624` and `batch-off=643`, while ordinary decode had
`GPU:8945664/CPU:0`. The source's multi-row gate/up batch-off branch declines
Metal, whereas the single-row path dispatches Metal. Historical v9 batch-off
ordinary/reject changed position-36 choice; the historical v9 batch-on reject
token trace is byte-identical to this run's Metal reject trace. These observations
support backend/path switching as a **contributing mechanism** to the earlier
within-Metal divergence. They do not isolate batching as the only variable:
batch-on also changes prefill, historical binaries/instrumentation differ,
and a previous batch-on reject versus batch-off ordinary comparison itself
differed. Batching has not resolved or qualified the earlier defect.

**E1 status after this review.**

| Requirement | Evidence status |
|---|---|
| Explicit authorization, admission/stop and cleanup for this sequence | Satisfied for this diagnostic only; no qualification authority implied. |
| Per-phase backend execution and completed IQ2 accounting | Evidenced for the four tested paths, with zero invalid/discarded work; injected failure and other execution paths remain open. |
| Mapped registration and lifetime | Bounded registered read and restricted process-owned lifetime have evidence; broader async, fault, abandonment, concurrent destruction, shutdown/reinit and independent safety review remain open. |
| CPU/Metal arithmetic and output parity | Not established: fixed-prefix top choices, NLL, routing, sampled state and hashes differ materially. Existing per-operation oracle is not a model-level acceptance contract. |
| KV/DeltaNet and rollback | One settled rejection position matches sampled values, hashes, routes, first-row layers and token traces within each backend; full numerical state, other depths, acceptance paths and repeated independent verification remain open. |
| Provenance and qualification | Source-linked diagnostic artifacts are preserved; authenticated independent qualification, the approved error/acceptance contract and review remain open. |

**Historical next-experiment proposal (capture completed below):**
if separately authorized after review and resource admission, capture the
first prefill row's layer-0 gate/up inputs, quantized activations, selected
experts and outputs on matched CPU/Metal paths, then run the existing
independent integer oracle on those captured inputs. Prefer a bounded isolated
single-operation replay when those exact first-prefill inputs are available;
the current overwritten operation dump cannot supply them. This tests whether
the observed earliest layer-stage split corresponds to the same arithmetic
mechanism; it will not by itself qualify model-state parity or justify relaxing
the safety gate. No further experiment is authorized by this recommendation.
E1 remains unqualified.

#### E1 review handoff: routing, capture and memory

This continuation starts at `782f670f`. Terra's read-only review verified the
28 raw artifact hashes and the main numerical, token, state and backend results.
The reconciliation below reads the preserved artifacts without changing them.

**Routing reconciliation.** The router format is `kv_len S row layer
id:weight ...`. Compare the settled rows keyed by `(kv_len + row, layer)`,
excluding the discarded second verify row. In each of the four CPU/Metal
pairs, 1,480 keys match and none are missing:

| Comparison of recorded values | Different rows | First in prefill row 0 |
|---|---:|---:|
| Ordered expert-ID sequence | 1,061 | Layer 32 |
| Unordered expert-ID set (membership only) | 562 | Layer 37 |
| Weight vector in selection order | 1,443 | Layer 1 |
| Weights compared by shared expert ID | 1,443 | Layer 1 |
| Ordered `(expert ID, weight)` sequence | 1,443 | Layer 1 |

These counts compare the recorded decimal weights exactly. The equal weight
and pair totals in this evidence do not make the predicates interchangeable.
Here are the exact ordinary-arm records, CPU first and Metal second at each layer:

```text
0 8 0 7 221:0.472956032 112:0.174802482 191:0.13393119 200:0.082175605 142:0.0640208572 39:0.034342505 241:0.0244572759 114:0.0133141056
0 8 0 7 221:0.472955972 112:0.174802467 191:0.13393122 200:0.0821756199 142:0.0640208721 39:0.0343425162 241:0.0244572721 114:0.0133141093
0 8 0 37 72:0.368761331 109:0.190404698 156:0.153971449 245:0.0721139088 62:0.0704060048 219:0.0547225326 244:0.0500591472 145:0.0395609587
0 8 0 37 72:0.376069605 109:0.183947191 156:0.159670904 62:0.0697900131 245:0.0671334118 219:0.0541951954 244:0.051387962 165:0.0378057435
```

Layer 7 changes all eight recorded weights with identical IDs and order. It
differs as a sequence or set of **pairs**, but has no selected-ID set change.
Layer 37 swaps the ranks of 245 and 62 and changes membership from 145 to 165.
Hy's 1,061 and layer 37 are correct for ordered IDs and first ID-set change,
respectively; Terra's 1,443 agrees with the ordered-pair comparison. The raw
records do not support identifying layer 7 as the first ID-set change.
`c/tools/c30e_e1_offline_analysis.py` now reports these predicates separately.
The new private report is `analysis/offline-routing-reconciliation-20261204.json`
under the preserved run, SHA-256
`69d279cfbbe3eb9718c8fe088010b6fc46f083def4e5234e449dc1d0d9428d3e`.

**First-prefill capture.** The new `C30E_FIRST_DIVERGENCE` profile uses the
teacher-forced prefill phase and exact chunk position, layer, row and `S=8`.
It creates one exclusive `C30EPF01` file per arm and rejects a second matching
write or a pre-existing path. Truncation, unexpected shape and malformed
expert mappings fail validation. The file records the pre-MoE residual,
normalized router input, logits fed to the probability transform, probabilities,
selected IDs and weights; for every selected expert, it records the actual
gathered row indices, weights, float inputs, signed activation codes and
scales, gate/up outputs, activation, down projection and whether Metal output
was consumed. The tail contains the routed weighted sum, the full MoE branch
and the final residual. No one-row replay stands in for prefill; an individual
expert can still legitimately have a different batch size from the outer `S`.
The earlier decode dumps and their reader remain available as historical evidence.

The independent oracle's `--prefill` mode reads the two layer-specific IQ2_XXS
tensors by expert offset and evaluates both gate and up against each arm's
captured quantized input, including all rows of the selected experts' batches.
First check the gathered IDs, row order, inputs, codes and scales. If they
differ, a direct backend-only arithmetic comparison is confounded even though
each arm can still be compared with its own reference. With matched inputs,
the cancellation-aware FP32 rounding envelope helps distinguish rounding-sized
differences from unexplained oracle outliers. It assumes ordinary finite
binary32 intermediates and is a diagnostic, not a tolerance or proof of a
particular reduction order. The oracle also checks the captured weighted sum
against a double-precision sum and the residual against a rounded addition.
Activation and down are observed downstream stages, without an independent
IQ3 down oracle. Growth through these stages or later layer frames is evidence
of amplification along the observed path; it does not establish causal attribution.

**Continuous memory measurements.** The comparison and bounded resource
runners share `c/tools/c30e_e1_memory.py`. It takes a baseline immediately
before launch, then samples every 500 ms by default and retains three
post-exit recovery points. In-process Darwin calls provide the kernel
`memorystatus_level` free percentage (the `memory_pressure -Q` metric),
pressure level, swap bytes, Mach compressor occupancy, cumulative page-ins
and page-outs, and libproc RSS and physical footprint for the target and
members of its dedicated process group. Process identity includes PID and
kernel start time when available. Shared pages can be counted in more than
one process's RSS; do not treat group sums as unique host residency. Detached
processes are outside this CLI experiment ownership contract.

JSONL rows retain monotonic times, arm, latest observed phase, group members,
host and process values, and baseline/previous deltas. Engine markers carry
their own monotonic timestamps for loading, registration begin/end, prefill
begin/end, decode, verify transitions and teardown when those phases occur.
The prefill-only profile ends before decode/verify. A short phase can have
markers but no host tick. `currentAllocatedSize` is captured at engine
boundaries when available and summarized as a boundary-sampled Metal allocator
peak. It measures allocated bytes rather than physical residency. Neither
allocator changes nor paging correlations establish a causal mechanism.

Full-target admission stays at free >=40% and swap <=2,600 MiB, with stops
at free <20%, swap >2,900 MiB or runtime >120 s. Bounded fixtures keep the
3,400 MiB admission ceiling, free <20% and swap growth >256 MiB stops, and
their configured timeout. Admission is rechecked by the native sampler before
launch. Missing free/swap aborts rather than silently dropping protection; an
abort terminates only the arm's dedicated process group and prevents later
arms. JSONL and the manifest retain peaks, actual gaps, measurement errors,
signals and cleanup/recovery evidence.

The bounded overhead fixture dirtied 4 MiB, owned a sleeping child, and held
each of loading, prefill and decode for about three seconds. Observer CPU is
process CPU time divided by wall time during the live arm, including polling
and JSONL writes, in percent of one core:

| Mode | Observer CPU | Largest same-phase gap: loading / prefill / decode | Largest sample cost | Full-period deadline misses |
|---|---:|---:|---:|---:|
| 500 ms | 0.269% | 510 / 510 / 509 ms | 1.36 ms | 0 |
| 250 ms loading/prefill, 500 ms decode | 0.351% | 260 / 260 / 509 ms | 1.64 ms | 0 |

Bounded overhead supports keeping 250 ms as an opt-in for loading and prefill;
500 ms remains the capture default. These are fixture measurements on this
host; target-load scheduling overhead and gaps remain unmeasured. The private
fixture, logs, JSONL and result are in `resource-phases/observer-overhead-20261204-v2/`;
`result.json` SHA-256 is `a45a565c61ffc2372288207b3f5925dc91e7cefa7bdbf396191d4526caf023c6`.
The bounded real Metal allocation/registration/read/teardown fixture passed
under the shared monitor (`resource-phases/continuous-memory-20261204-v1/`).
The 23 bounded tests passed, including real synthetic CPU `S=8` MoE with
four gathered rows, wrong position/layer/shape/phase, repeated and pre-existing
capture rejection without overwrite, truncation, an injected gate-output
outlier, missing baseline/runtime safety readings and owned-child cleanup.

**Prepared procedure (historical; requires separate authorization to reuse).** The isolated build
is `first-divergence/gated-first-prefill-20261204-v1/qwen36-trace`, SHA-256
`fd11391ea0411779cef14712cf4e58041021edd58936bbb470e6ce37f4169808`.
The build directory records source and artifact hashes. The check-only run
`first-prefill-20261204-v1-check` passed at free 79%, swap 1,293.12 MiB,
and launched no engine. Reverify the build and the frozen prefix/model
provenance and repeat `--check-only` with a new run ID before any authorized
execution. Use only the two ordinary arms, sequentially, with batch enabled:

```sh
E="$PWD/../c30e-e1-evidence"
B="$E/first-divergence/gated-first-prefill-20261204-v1"
# Check-only is safe; use a fresh ID each time.
# Only after separate authorization, use --execute in its place and a fresh ID.
env -i PATH="$PATH" HOME="$HOME" python3 c/tools/c30e_e1_compare.py \
  --check-only --run-id '<fresh-id>' \
  --binary "$B/qwen36-trace" \
  --binary-sha fd11391ea0411779cef14712cf4e58041021edd58936bbb470e6ce37f4169808 \
  --prefix "$E/first-divergence/prefix36.json" \
  --arms cpu-ordinary,metal-ordinary --batch 1 --first-prefill-capture \
  --memory-interval 0.5 --timeout 120
```

Both arms must complete with matching capture coordinates, exclusive expected
backend work, registration and phase coverage, and clean monitor teardown.
Each arm runs the actual eight-token prefill and stops before a decode
forward. On an authorized successful run preserve the evidence and execute the
read-only oracle, using the same verified GGUF the engine opened:

```sh
python3 c/tools/c30e_e1_dump_oracle.py --prefill \
  --cpu "$RUN/cpu-ordinary.prefill-op" --metal "$RUN/metal-ordinary.prefill-op" \
  --gguf "$VERIFIED_GGUF" > "$NEW_PRIVATE_ORACLE_REPORT"
```

At the preparation checkpoint `0cb0eab1`, no new target run had taken place.
The subsequent authorization and its sole execution are recorded below.

#### Authorized two-arm first-prefill diagnostic — completed

Independent review accepted the source preparation for this bounded
diagnostic. One authorization covered exactly `cpu-ordinary,metal-ordinary`,
in that order and in a clean environment, with `--batch 1
--first-prefill-capture --memory-interval 0.5 --fast-loading-memory --timeout 120`.
Both exited 0, with no retry, stop, decode forward or verification forward.
The checks verified exclusive consumed backend per arm, complete capture and
memory phase coverage, and successful cleanup. Ollama stayed unloaded.

**Provenance and admission.** The preparation manifest verifies the compiled
sources and objects, compiler identity, the gated binary, target GGUF and
snapshot resolution, frozen prefix and both frozen production binaries.
The final Python sampler matches the reviewed `0cb0eab1` checkout and the
`observer-overhead-20261204-v2` manifest; the earlier C build manifest
predates that sampler-only finalization. The 11,819,399,456-byte GGUF
rehashed to `627e2b05f83088448e27861ec392d56efc2b178783cae5adfa4ad2d988441203`
with caching disabled on the verifier's read descriptor; both engine logs
name that file. Fresh independent checks found no experimental process or
listener. Check-only admitted at free 79%, swap 1,269.12 MiB. Immediately
before execution, independent and harness checks both read free 78%,
swap 1,269.12 MiB. The monitor reapplied admission before each launch.
An independent post-run check found free 74%, unchanged swap, no
experimental process or listener, and unchanged frozen/run artifact hashes.

| Arm | Live target | Prefill marker interval | Consumed IQ2 output-row dots (GPU / CPU) | Registration |
|---|---:|---:|---:|---|
| CPU ordinary | 5.239 s | 1.729 s | 0 / 2,555,904 | Disabled |
| Metal ordinary | 8.413 s | 5.443 s | 2,555,904 / 0 | 78 intervals, 5,399,347,200 bytes, zero failures |

Both reports have zero invalid operations, discarded completed GPU rows and
pending CPU operations. The fresh run directory and capture files were created
exclusively; each capture is 266,808 bytes and has a valid completion footer.
All 14 raw artifact hashes were rechecked in the offline analysis.

**First differing boundary.** Both files identify position 0, layer 0, row
0, outer `S=8`. Ordered expert IDs are
`112, 238, 120, 254, 200, 56, 148, 153`, with bit-identical weights.
The post-sublayer residual, normalized router input, logits, probabilities,
all gathered float gate/up inputs, signed activation codes and scales match
bit for bit. Every expert batch contains row 0; expert 148 also contains
row 3 on both paths. The batch sizes and row order therefore match, including
the actual two-row expert invocation. CPU consumed CPU results for all eight
experts; Metal consumed Metal results for all eight. The earliest observed
split is at **IQ2 gate/up output**: both matrices differ, and the capture
does not order the two computations within that boundary.

Absolute differences are maxima over the selected first row; normalized
differences divide by the peak absolute CPU value of each stage:

| Stage | Lanes changed | Max absolute | Normalized |
|---|---:|---:|---:|
| Gate | 1,861 / 4,096 | `1.43051e-6` | `2.95273e-7` |
| Up | 1,932 / 4,096 | `4.76837e-7` | `1.19886e-7` |
| Activation | 2,082 / 4,096 | `9.53674e-7` | `3.67391e-7` |
| Down | 14,160 / 16,384 | `7.45058e-8` | `3.26990e-7` |
| Weighted routed sum | 1,665 / 2,048 | `1.11759e-8` | `1.48511e-7` |
| Full MoE branch | 1,587 / 2,048 | `1.11759e-8` | `1.12591e-7` |
| Final residual | 1,326 / 2,048 | `1.49012e-8` | `3.32956e-8` |

The independent integer/double-precision oracle evaluated all nine gathered
rows per matrix per backend, 4,608 lanes per matrix. Below, normalized error
uses the peak absolute oracle reference across those rows:

| Backend / matrix | Max absolute to oracle | Normalized | Indicative FP32 rounding-envelope outliers |
|---|---:|---:|---:|
| CPU gate | `1.23756e-6` | `2.55445e-7` | 0 / 4,608 |
| Metal gate | `4.60334e-7` | `9.50178e-8` | 0 / 4,608 |
| CPU up | `3.09175e-7` | `7.77322e-8` | 0 / 4,608 |
| Metal up | `1.96619e-7` | `4.94336e-8` | 0 / 4,608 |

The pooled worst absolute errors also occur in the selected first row. The
weighted sums differ from their own double references by at most
`1.07127e-8` CPU and `6.81244e-9` Metal (normalized `1.42356e-7` and
`9.05276e-8`). Each final residual exactly matches its own independently
rounded addition. The gate/up result is consistent with implementation
rounding/reduction order on matched data and shape; this comparison does
not isolate every rounding operation or independently test IQ3 down.
The oracle envelope is diagnostic. No arithmetic defect was established,
and the split is not classified as benign: in the same row the layer-frame
maximum reaches `0.423498`, layer 39 post-MoE reaches `0.399168`, and the
first expert membership change remains layer 37. The one scored token has
the same top ID (16) but different logits and NLL (`1.672729` CPU,
`1.747465` Metal). These are observed downstream differences without
a causal intervention or a model-level acceptance criterion.

**Continuous memory timeline.** Phase assignment below uses engine
`CLOCK_MONOTONIC` timestamps, not receipt times: registration markers
were read up to 215 ms later. Host and process metrics are periodic
samples; phase endpoints can fall between them. Rates use the first
and last samples entirely within each phase. Compressor changes describe
net system-wide occupancy, and page-in/out counters are host-wide;
neither indicates which process or allocation caused a change.

| Arm / phase | Free, first → last | Target RSS MiB, first → last | Footprint MiB, first → last | Compressor MiB, first → last | Page-ins/s / page-outs in sampled span |
|---|---:|---:|---:|---:|---:|
| CPU loading | 78 → 68% | 583 → 1,659 | 580 → 2,617 | 1,122 → 2,690 | 25,585 / 13 |
| CPU prefill | 67 → 66% | 1,875 → 3,467 | 2,766 → 2,773 | 2,795 → 2,974 | 58,828 / 17 |
| Metal loading | 72 → 70% | 721 → 2,711 | 718 → 2,704 | 2,157 → 2,293 | 2,965 / 0 |
| Metal prefill | 68 → 38% | 2,801 → 519 | 2,810 → 2,815 | 2,421 → 6,355 | 54,537 / 100 |

- **Registration:** Metal allocator accounting jumped from 475,136 to
  5,399,822,336 bytes in 0.937 ms, exactly the registered byte count
  added to the starting allocation. The closest physical samples straddle
  a 255 ms window, including the end of loading and the first 203 ms of
  prefill: RSS grew 90 MiB and footprint 106 MiB in that wider window,
  while host free fell 70% → 68%. The no-registration CPU arm also grew
  across its corresponding window (216 MiB RSS and 149 MiB footprint).
  There was no sample inside the registration interval, so these values
  do not isolate its physical effect. The allocator jump is not a
  5.03 GiB physical-residency measurement.
- **Prefill and paging:** Metal's largest free-memory decline and the
  change from pressure level 1 to 2 occurred in prefill, which consumed
  GPU expert work. The first level-2 sample was 3.494 s after prefill
  began. Free reached a sampled low of 37%; compressor occupancy peaked
  at about 6,398 MiB while footprint stayed near 2,815 MiB and
  RSS fell. Metal allocation increased only another 311,296 bytes by
  the prefill-complete boundary. CPU already saw substantial compression
  growth while loading, and its prefill stayed at pressure level 1.
  Page-in rates rose during prefill for both; the entire measured
  baseline-to-recovery deltas were 197,374 page-ins / 30 page-outs on
  CPU and 307,392 / 100 on Metal. Swap stayed at 1,269.125 MiB at
  every tick. These are temporal associations with the phase, not
  per-expert attribution or a controlled CPU/Metal memory comparison:
  the arms ran sequentially from different compressor baselines and
  file-cache warmth was not controlled.
- **Recovery and peaks:** Sampled target RSS/footprint peaks were
  3,467/2,773 MiB CPU and 2,801/2,815 MiB Metal. These are sampled peaks,
  and the highest observed Metal allocation (5,400,133,632 bytes) is a
  boundary counter. Both targets exited without owned children or
  signals; all three recovery samples per arm have no target process.
  By the final recovery sample free rose to 72% CPU and 63% Metal;
  compressor occupancy fell to 2,161 and 3,474 MiB respectively, still
  above the respective 1,005 and 2,160 MiB arm baselines. Metal returned
  to pressure level 1. The short recovery window shows partial host
  recovery, not a return to baseline.
- **Observer cost:** Live-arm observer CPU was 8.325 ms / 5.239 s
  (0.159% of one core) for CPU and 15.692 ms / 8.413 s (0.187%) for
  Metal. Largest same-phase gaps were 255/255 ms (CPU loading/prefill)
  and 255/261 ms (Metal); largest scheduled start-to-start gap across
  the whole observation, including the 500 ms recovery interval, was
  505 ms in each arm. Sample collection maxima were 0.773 and 3.844 ms,
  with zero full-period deadline misses. Neither short registration
  interval nor CPU teardown had an interior periodic sample.

**Reproduction and evidence.** The private run is
`probe-20261204/comparison/first-prefill-authorized-20261204-v1/`
under the existing evidence root. Its fresh `-check/` and `-preparation/`
siblings hold check-only, resource snapshots and source/model provenance.
`comparison-result.json` SHA-256 is
`30502d41d92d679b0f8b973a59ab62025f39edab0041589e41443a329b6305d8`.
`analysis/oracle.txt` SHA-256 is
`bd8a6dbb17e60d37789cfdecac6e59fbc99a91f46727b8d0075154fb57ae5657`.
The structured offline report `analysis/prefill-review.json` reproduced
byte-for-byte, SHA-256
`7d5782fbee25ecbdd4455682e803dcc193bdc2df0320cc1c3294ad5dd66a942b`:

```sh
python3 c/tools/c30e_e1_prefill_analysis.py --run-dir "$RUN" \
  --provenance "$RUN-preparation/provenance.json" --out "$NEW_PRIVATE_JSON"
```

This command verifies trace hashes, reads the verified GGUF through the
bounded header window and selected experts' gate/up ranges, and never starts an engine.
No production code or safety contract changed in this execution checkpoint.
The authorization is spent. Stop for independent review; **E1 remains
unqualified.**

#### E1 qualification decision review

**Disposition at `42c0260f`: E1 remains unqualified.** Independent source
review recognizes the first-prefill finding. It does not supersede the
original [E1 contract](#phase-e1--metal-capability-development-and-independent-qualification),
the [public-operation matrix and its correction](#e1-exhaustive-public-operation-coverage-matrix-implementation-checklist),
the [target applicability decision](#target-applicability-assessment-qwen36-35b-a3b-ud-iq2_xxs-2026-12-03),
or the [approved target ownership matrix](#target-production-ownership-decision-and-acceptance-matrix).
The following is an evidence inventory and a decision for review, not an
execution authorization. Satisfied means the stated criterion passed within
its stated scope; partial means some coverage exists; outstanding means a
required deliverable or case is missing; blocked means the gate cannot close
on the evidence or authority available now.

##### Qualification inventory

| Original obligation | Status and evidence at this checkpoint |
|---|---|
| Operation-by-shape and capability inventory: weight formats, dimensions, phases, guards, dependency/eligibility, hardware versus implementation limits and fallback reasons | **Partial.** E0 static map plus the target applicability/inventory sections identify reachable IQ2 gate/up, incompatible fused GLM shapes, CPU state work and dense/down formats. Target observations establish the sampled phases and paths below. Finish an evidence-linked target matrix including explicit refusal/fallback reasons and unobserved cases; a device request or aggregate CPU total is insufficient. |
| D1: bounded page-aligned zero-copy ranges under `maxBufferLength`, complete coverage for each access and no partial publication | **Satisfied for tested registration and target dispatch; lifetime tracked separately.** The whole 11.82 GB shard exceeds the reported 9,534,832,640-byte buffer limit. The target registered 78 bounded intervals (5,399,347,200 bytes); the reviewed registration-conflict fixture proves staged unwind, prior-owner survival and matched mapped/copied fallback ([ownership matrix](#target-production-ownership-decision-and-acceptance-matrix)). |
| D2–D4: batching already-ready gate/up rows, gate/up multi-dispatch, per-matrix eligibility and CPU fallback, without a scheduler | **Partial.** [Boundary and numerical fixtures](#iq2-numerical-and-shutdown-progress-2026-12-03-still-not-e1-safety-qualified) cover 64 at the API limit and 65/128 refusal without output mutation; engine 65-row chunk fallback is a separate test. Copied/registered offsets, distinct matrices, overlaps and partial multi-resolve have focused checks. The target capture proves actual outer `S=8`, with seven one-row batches and one two-row batch among the eight captured experts; the four-arm run also proves verify participation. Carry the positive and negative cases into the final candidate's matrix, including mixed-format, disabled/unavailable, unregistered and invalid/uncovered shapes. No D5 implementation is in scope. |
| Actual device initialization, eligible registered dispatch, completion and consumption for supported phases | **Satisfied for the positive target requirement and the recorded cases.** The [four-arm diagnostic](#authorized-four-arm-diagnostic--completed-not-qualification) attributes consumed IQ2 row dots separately to prefill, ordinary decode and controlled verify. The [two-arm diagnostic](#authorized-two-arm-first-prefill-diagnostic--completed) independently localizes prefill with 2,555,904 consumed dots on the intended backend in each arm, agreeing registration/accounting reports, zero invalid/discarded work and zero pending CPU. These runs do not qualify other paths or error outcomes. |
| Final phase/outcome ledger: distinguish requested, eligible, attempted, completed, consumed, discarded and CPU recomputed; preserve legacy attribution | **Partial.** Matched traces and bounded validator controls cover the diagnostic CLI/reference paths, including missing/invalid evidence rejection. The `11e74a5c` continuation proves second-GEMV and later-chunk pre-submit failure accounting (`CPU=2 / discarded GPU=1`, `CPU=130 / discarded GPU=128`) and selected CPU scratch-allocation failures. `q36_step_rows` has a synthetic phase control, not a live mux attribution result. Complete applicable fallback/failure and serving-path coverage, including post-submit faults and failed CPU recomputation without false success. Keep historical counters in their own semantics. |
| Registration and dispatch lifetime: owner/generation and full-range resolve under lock, all-or-unwind, retirement before drain, no early free, unrelated B progress and lock order | **Partial overall.** Lease-handover/registry follow-ups give A/B acquire–pause–retire–complete, duplicate/overlap and retiring-generation evidence; row 3 records a two-joiner fixture. The ownership review accepted applicable synthetic registered IQ2 lifetime. Finish the exact-candidate caller/owner/free-unmap and lock-order audit, including replacement/refusal, aliases, multiple retire waiters and failure before/after submission; prove no deadlock or release before a command terminal. |
| Target CLI/serve mapping and CPU fallback ownership | **Satisfied within the approved process-owned contract.** Reviewed source and focused transaction, registered CPU fallback and real-dispatch-then-injected-pre-submit fallback controls are in the [ownership matrix](#target-production-ownership-decision-and-acceptance-matrix). No concurrent target model destruction is required. Existing approval does not cover forced exit as graceful drain, standalone concurrent backend shutdown in serving, post-submit failure or other adapters. Retain the actual initialization/unwind, worker/mux and mapping-owner applicability in the final audit. |
| Backend-wide teardown, shutdown/reinit and admitted-work exclusion (matrix rows 1–14, 17–21, 23–27 where applicable) | **Partial.** IQ2 and older GEMM shutdown/reinit, admitted query vs closure, copied-tensor pre-commit teardown, slot/async interleave, sync MoE, spin and normal/ASan lifecycle suites give bounded evidence. The [matrix correction](#e1-exhaustive-public-operation-coverage-matrix-implementation-checklist) governs old `done` labels: closed-admission refusals, sequential cycles and unrelated stress do not prove admitted tensor/slot/wrap/zero-copy or persistent-state destruction. Close remaining accounting/status, resource-owner and in-flight interleavings; include spin start/stop/shutdown and affected shared operations. GLM fused attention/layer runtime parity is outside target scope; that does not waive a shared lifetime row. Keep the GLM RMS failure and unresolved in-flight attention/layer and clamped-MoE coverage visible for scope review. |
| Async, pre-/post-submit faults, abandonment and exactly-once terminal (notably rows 15–16) | **Partial; synchronous IQ2 post-submit fault evidence outstanding.** The [teardown continuations](#teardown-serialization-and-async-handle-continuation-2026-12-03) and linked shutdown follow-ups have pending/abandon, injected finish-fault and shutdown/slot evidence on historical candidates. The finish hook is not a synchronous IQ2 command-buffer fault. Reconcile the final handle/lease and caller contract against those versions, including completion without consumption, pre-submit unwind, no scatter on fault/abandon, exactly-once release, and what happens if a handle is never consumed. Target Qwen uses synchronous IQ2, so these generic async cases are shared-backend safety evidence. |
| Standalone GPU KV write/clear, row 22; D5 and out-of-target capabilities | **Satisfied for the approved KV refusal behavior.** Open/closed tests verify no submission/state mutation by the two refused calls (row 22); CPU KV remains authoritative. GPU KV repair is explicitly deferred to the E4/E4.5 relevance gate. IQ3 down stays CPU, with D5 requiring separate approval. The lack of an independent IQ3 down oracle limits arithmetic attribution; GPU down development and unrelated GLM numerical repair are not E1 target exit criteria. |
| Kernel gates, quantization semantics and batch-one identity | **Satisfied for the retained fixture cases; wider arithmetic coverage partial.** Preserve `Q36_EXP_I8` off, `max_norm <= 1e-5` against integer reference, `<= 0.01` against f32, and byte-identical single-row Metal GEMM/multi versus the legacy Metal GEMV as checked by `test_iq2_xxs_metal.c`. The sole [approved 256x1 exception](#approved-numerical-distinction-2026-12-03) requires CPU-integer/f32 in `[0.01191, 0.01193]` and GPU/f32 at most that baseline plus `1e-5`, same denominator; observed `0.01192187`, `0.01192225`, and GPU/integer `3.791271e-7`. The actual-data prefill oracle is additional sampled evidence, not a new acceptance tolerance. |
| Target numerical output and state for matched prefill, ordinary decode and verify | **Blocked.** Source-linked identical-prefix diagnostics exist for all three, but observed CPU/Metal output, routing and state differ. The four-arm ordinary pair differs at 2/30 top choices, 562/1,480 expert memberships (1,061 ordered-ID and 1,443 weight/pair differences), and 1,157 layer-state hash rows. Full-vocabulary logits are not in those traces. Numeric DeltaNet recurrence/conv and KV key/value coverage is sampled (ordinary 133/180 samples exact; layer-3 KV-key max sampled difference `0.18945312`), not complete state magnitudes. No approved acceptance contract resolves the observed discrepancies. |
| Target speculative verification, acceptance, rollback and subsequent continuation | **Blocked.** Historical Metal acceptance and post-rejection state differed from the same-backend ordinary reference, with a changed eventual token after rejection; the surviving first row can already differ before restore. Batch-on four-arm evidence at one controlled rejection at position 34 matches settled samples, layer hashes, traces and continuation **within each backend**, not cross-backend numerical state. Other depths, acceptance and repeated/other applicable verify paths remain outstanding. Preserve the speculation safety gate. |
| Memory requirements, execution cost, stability and resource/cleanup controls | **Partial.** The bounded resource fixtures, monitor failure/cleanup controls and both authorized sequences give scope-limited measurements; the earlier stopped Metal arm remains negative stability evidence. The two-arm sequence met its admission/stop conditions and cleanup. It does not establish an operating envelope, repeatability or comparative cost under matched baselines; see the memory decision below. |
| Frozen baseline, isolation, provenance, C30d compatibility and privacy | **Satisfied for recorded preservation; qualification deliverables partial.** Frozen binary hashes, retained services and private artifacts, isolated builds, phase traces and manifests are documented with each diagnostic. Independent offline review verified the four-arm 28 raw hashes, and the first-prefill report reproduced byte for byte. Historical partial manifests remain limited. The E1 C30d 19-region envelope/no-double-counting and privacy-filtering deliverables are **outstanding**; private evidence storage does not validate filtering, and sampled phase accounting does not prove envelope compatibility. The full unified trace/overhead gate remains E2/E3. |
| Independently reproducible qualification and approval | **Blocked.** Source review, hash checking, diagnostic reproduction and the scoped ownership approval are evidence, not final sign-off. `c30e_e1_preflight.py` is a fail-closed input validator; author-supplied `passed` fields plus hashes do not authenticate who produced or approved an artifact or bind it to runtime. A named independent verifier or user-controlled verification authority and the final evidence binding and sign-off are outstanding. |

For the remaining shared rows, audit admission and in-flight shutdown
separately from independent resource destruction: row 4's admitted `mem_info`
test does not close row 4a concurrent `stats`; rows 5–6 and 17–19 need the
actual tensor/slot/wrap users; rows 20–21 and 23–24 need the applicable copied
or persistent-state owners. Rows 11–12 and 14 retain their in-flight dispatch
gaps; row 25's sequential spin result does not close concurrent start/stop.
Row 26 supplies the controlled hooks, and row 27 retains the approved target
ownership result above. In current `c/backend_metal.mm`, end and abandon both
delete the async handle. The terminal mutex alone cannot protect a second
caller accessing the freed handle. Review must establish who owns and
serializes the terminal and how shutdown makes progress; evidence for an
explicit abandon does not prove progress for an orphaned handle.

##### Numerical contracts and backend substitution

1. **Mathematical correctness.** Compare both implementations against the
   independently reconstructed IQ2 dot for the same packed weight data and
   exact activation codes/scales, separately from activation quantization
   error against an unquantized f32 reference. In the first-prefill capture
   the router, IDs/weights, gathered rows, floats, codes and scales match
   bitwise. The earliest observed split is gate/up, with zero indicative
   rounding-envelope outliers in 4,608 lanes per matrix/backend. Metal has
   smaller maximum normalized errors on these samples: gate `9.50e-8`
   versus CPU `2.55e-7`, up `4.94e-8` versus `7.77e-8`. This supports
   reduction-order rounding as an explanation. It does not rank either
   implementation across all inputs or make CPU the mathematical truth.
2. **Bitwise reproducibility.** Exactness is a particular assertion about
   fixed input, build, shape, backend and execution order. The retained
   batch-one API assertion and same-backend synthetic S=1/S=2 checks are
   useful controls; the captured CPU and Metal outputs themselves are
   not bit-identical. Kernel tolerances do not imply exact routing, token
   selection, cache bytes or repeatable mixed execution.
3. **Model-level acceptability.** Decide in advance which outputs and state
   must be exact, and which may differ under independently justified
   metrics, limits and coverage. Specify denominators, finite-value checks,
   worst-case and tail reporting, full-logits and token/NLL criteria,
   separately assessed router IDs/order/weights and near-boundary
   decisions, and KV/DeltaNet numeric limits over layers, positions and
   context, including subsequent continuation. Use matched model, inputs,
   initial state, layout, precision and decode/sampling controls. An approved
   exact requirement cannot be replaced by an empirical tolerance. The
   same prefill row goes from residual max difference `1.49e-8` at layer 0
   to `0.399168` at layer 39 post-MoE; neither the local oracle nor agreement
   on one scored top ID decides whether that is acceptable.
4. **Speculative consistency.** Starting from the same checkpoint, compare
   verification and ordinary execution for the same accepted prefix using
   the approved reference/semantics: token decisions, retained and discarded
   rows, cache lengths/positions, KV and DeltaNet snapshot/restore,
   sampling state where applicable, and subsequent ordinary continuation.
   Cover acceptance, full and partial rejection at applicable depths, and
   repeated transactions. Check the first surviving row *before* rollback
   as well as the settled state; a correct restore can retain a state that
   was already different. Backend switching has supporting evidence as a
   contributor to the historical split, without isolating it from row shape,
   batching, route changes and other invocation differences.

Safe alternation would need an explicit state-transition contract for permitted
CPU→Metal, Metal→CPU and fallback boundaries, compared with pinned routes on
matching input and initial state. It must identify backend/shape provenance,
define quiescent commit or a validated atomic handoff, preserve state layout
and lifetime through completion, and make unsuccessful work invisible:
drain before reuse, discard partial GPU results, and commit successful
recompute exactly once or fail closed. Qualify mixed order and repeated
switches, including at verify/rollback boundaries if ever supported, against
the approved output/state criteria and exact transaction invariants. If exact
session decisions are required, a common reproducible implementation or an
explicitly qualified repeatable execution policy is needed; an error bound
on a projection cannot ensure exact choices near routing or token thresholds.
Session pinning is an engineering option for review, not an automatic cure:
failure fallback or verify can still change the effective path. Neither policy
is approved here.

##### Value of a local counterfactual

The two `C30EPF01` captures would support a narrowly bounded replay, if
separately reviewed. First require each arm's unmodified replay to reproduce
its captured boundary using the recorded row mapping, ordered weights,
actual scatter order and rounding. With fixed weights and pre-MoE residual,
swap one or all selected experts' captured *down outputs*, then recompute
weighted reduction and residual, holding the shared contribution fixed
only if available and validated. Otherwise end at routed sum: the capture
stores routed and full MoE values, not a separately captured shared vector,
and subtraction of rounded outputs cannot recover it exactly. An explicit
double reference can quantify local sensitivity, but should not be reported
as reproducing production accumulation without the baseline checks. The
existing oracle already compares each arm's routed sum with its own double
reference and reproduces its rounded residual addition.

Swapping captured gate/up arrays alone can test the paired activation with
the correct source arithmetic; isolating their effect through down would
also require faithful, independently validated IQ3 weights, activation
quantization and down evaluation. Reusing the other arm's down values
cannot isolate gate from up or distinguish inherited error from down's own
rounding. These tests could measure local contribution and validate the
capture boundary if a concrete question remains. They cannot reconstruct
the uncaptured prefill rows, later routing/attention/DeltaNet state or the
layer-37 membership and token counterfactuals. No causal replay is needed
to close the already-localized first boundary, and it would not discharge
any model-state or speculative gate. No replay or full-model intervention
was implemented or executed for this review.

##### Memory findings and phase ownership

| Measure | What the continuous two-arm record establishes |
|---|---|
| Metal allocator accounting | `currentAllocatedSize` grew by 5,399,347,200 bytes (5.03 GiB) across a 0.937 ms no-copy registration over existing mappings, then by 311,296 bytes by prefill complete. This is device allocation accounting, with an observed boundary maximum, not resident bytes or peak scratch. The 255 ms physical bracket spans loading and the first 203 ms of prefill; no periodic sample isolates registration. |
| RSS and physical footprint | RSS describes resident mappings at the process sample; physical footprint is the OS's charged memory measure, with different treatment of shared/file-backed and compressed memory. Sampled RSS/footprint maxima were 3,467/2,773 MiB CPU and 2,801/2,815 MiB Metal. Metal's RSS fell during prefill while footprint stayed near 2,815 MiB. Neither metric can be added to the Metal count to infer total physical residency or a true peak. |
| Host memory pressure and compression | CPU sampled free minimum 66%; Metal 37%, with pressure level 1→2 during prefill and compressor occupancy peaking near 6,398 MiB. Occupancy is a host-wide stock, not a compression rate, attribution or swap count. Final recovery free was 72%/63%; compressor 2,161/3,474 MiB versus 1,005/2,160 MiB arm baselines. Metal returned to level 1; recovery was partial. |
| Page activity and swap | In-phase sampled page-ins/s rose from roughly 25,585 to 58,828 on CPU and 2,965 to 54,537 on Metal; baseline-to-recovery host totals were 197,374/30 and 307,392/100 page-ins/page-outs. These counters include activity outside the target; page-ins do not imply swap reads or identify who faulted an expert page. Swap usage stayed 1,269.125 MiB at every sample in this run. The earlier stopped Metal arm's swap increase during execution and the four-arm Metal-reject increase remain part of the stability evidence. |

CPU ran first; compressor baselines differed, cache warmth was uncontrolled,
and there is one observation per arm in the latest sequence. Engine monotonic
markers locate the pressure warning in prefill, but host co-activity, demand
reads, cache residency and transient scratch are not resolved by phase
association. The 250 ms fast cadence had largest prefill gaps of 255/261 ms
and live observer CPU cost of 0.159%/0.187% of one core; zero full-period
misses do not imply detection of sub-period peaks. Live target times were
5.239/8.413 s and engine prefill intervals 1.729/5.443 s (CPU/Metal).
These are bounded observations, not controlled backend cost estimates.
The bounded untouched versus touched mapping fixtures support separating registration accounting
from physical page use. They do not measure the target's registration-only
residency or reproduce its pressure.

E1 needs bounded resource/cost evidence and stability for the capability
being qualified, including reliable admission, stopping and cleanup; pressure
does not decide numerical correctness. Preserve full-target admission at
free ≥40% and swap ≤2,600 MiB, with stops at free <20%, swap >2,900 MiB
or runtime >120 s. Bounded fixtures retain free ≥40%, swap ≤3,400 MiB
and stops at free <20%, swap growth >256 MiB or configured timeout.
Loss of safety-critical readings stops the owned process group and remaining
arms. E2/E3 own calibrated host/device timeline coverage, valid correlations
from command/dependency phases to
resource samples, overhead/drop controls and explicitly unobservable
quantities. Controlled variation of cache warmth, arm order, context/reuse
and contention belongs to later authorized surveillance workloads (E4/E5).
C31 owns any later placement, working-set/paging, admission/orchestration
or contention policy and its trade-offs. This diagnostic does not select one.

##### Minimum E1 closeout and decisions for approval

1. **Review the scope and bind existing evidence first.** Assign a named
   independent verifier or user-controlled evidence authority. Map retained
   source, transitive inputs, compiler/build flags, objects/binary, target
   snapshot, configuration, trace identities and outcomes to each applicable
   matrix row. Reuse accepted evidence where the verifier can establish
   applicability to the candidate; historical test labels or reconstructed
   provenance cannot fill a missing row. Keep the approved process-owned
   target boundary and explicit GLM/KV/D5 applicability decisions; any change
   to a shared-backend requirement needs explicit review.
2. **Close only the uncovered safety/accounting cases.** Complete the
   caller/owner audit and deterministic coverage map; use controlled
   barriers and bounded watchdogs for unresolved admitted-work, retirement,
   concurrent destruction, async terminal, shutdown/reinit and fault races.
   The highest-priority missing target control is a synchronous IQ2
   post-submit failure with verified terminal-before-release, correct
   discard/recompute or fail-closed state, and exact phase accounting. Make
   the async terminal ownership and progress contract explicit for the
   applicable shared APIs. Finish C30d envelope and privacy evidence for the
   E1 diagnostics. Repair only demonstrated defects under separate approval;
   do not use ordinary successful inference as a lifetime test.
3. **Decide the model-level and speculation acceptance policy before further
   measurement.** Approve exact invariants, reference, metrics and coverage
   for prefill/decode/verify, full applicable KV/DeltaNet state, routing,
   token decisions and speculative continuation. Decide whether any observed
   output divergence is permitted by a justified contract, or requires a
   reviewed engineering remedy; record an explicit failure if the required
   contract cannot be met. Preserve the existing kernel gates and safety
   policy. A proposal to restrict execution to a pinned policy or to change
   E1's verify obligation requires explicit approval and cannot count as
   evidence that the original requirement passed.
4. **Only under new authorization, obtain the irreducible evidence gaps.**
   After safety and policy review, use the smallest applicable fixtures or
   separately authorized source-linked target workload that captures missing
   output/state, acceptance/rejection and continuation cases with phase
   dispatch and bounded memory/cost/stability evidence. A rerun of the spent
   first-prefill sequence would not answer these questions. Apply the
   approved resource checks and monitor fail-closed behavior, and bind new
   results to the candidate and acceptance contract.
5. **Stop for independent disposition.** Record pass, failure or unresolved
   evidence per gate, and require independent approval before E1 can be
   called qualified. This documentation review loaded no model and ran no
   experiment. **E1 remains unqualified; no E2, C31 or Hy4 implementation
   is authorized by this review.**

#### E1 safety and evidence-binding closeout

**Disposition:** Independent review accepted `1c511eb6` as the closeout
inventory. This continuation adds one bounded post-submit control and
reconciles the retained evidence with that candidate. No full-target model
was loaded. E1 still needs independent safety, numerical/state and evidence
approval. The process-owned Qwen CLI/serve contract remains the approved
ownership boundary, including initialization/unwind, process-lifetime GGUF
mappings and the absence of a supported concurrent model-destruction path.
Graceful standalone backend shutdown, forced process exit and other adapters
have different contracts.

##### Evidence carried forward

| Retained evidence | Candidate binding and disposition |
|---|---|
| Independently reviewed four ownership fixtures and lifecycle-only relink at `5e166d77` ([hashes and limitations](#target-production-ownership-decision-and-acceptance-matrix)) | Git blobs at `5e166d77` reproduce the reviewed engine `a244f3d0…`, backend `a828429d…` and header `737c28c4…` SHA-256 values. Through `1c511eb6` the only backend/header change is `92732d05`'s gated pre-submit failure injection; `test_iq2_xxs_metal.c` is unchanged. Reuse controlled registration/overlap, retire/unrelated progress, IQ2/older GEMM shutdown/reinit, copied teardown, async terminal, sync MoE and spinner evidence for the tested interleavings. Engine accounting, failure handling and diagnostics did change; the old executable does not attest to current ledger semantics. Source review retains the Qwen mapping, owner-hold, GQ allocation/free and CPU-fallback boundary; the new dense fixture exercises that current entry. The older manifests' transitive-header and temporary-binary limitations remain. **Two historical `5e166d77` build artifacts (the lifecycle-only relink binary `a899c69b6558bb2ba85d20f582efc84f979ed0152054b695d77af719857ab61a` and the four-fixture backend object `62b2ea9467bef6ad7a4aea67137b4110002231b5d76f9e0f101f81badcd22a0e`) are recorded and independently reviewed hashes, not recovered for fresh byte verification.** |
| Historical normal/ASan teardown runs and `query-close`, `kv-refusal`, partial multi-resolve and 64/65/128 boundary controls | Retain the exact scope of each fixture and source revision as recorded above. Same source path or successful shutdown is not evidence for all admitted-call interleavings. Reuse open/closed KV refusal as refusal evidence and 65/128 tests as API rejection, distinct from caller chunking. **The `query-close` evidence is limited to the single admitted `mem_info` interleaving; no paused positive race was recorded for `max_buffer_length` or affine queries. The `async2` shutdown contract was superseded by the later `90a06330` final lifecycle suite (C2 backend `2a9b0f9b…`, test source `2e7c88b4…`).** |
| `11e74a5c` continuation and later accounting fixes | Retain second-GEMV and later-chunk **pre-submit** refusal, CPU scratch-allocation and phase-entry controls as versioned evidence. The current synthetic fixture uses `matmul_d` for dense and the actual pair/chunk helpers plus their CPU recompute/completion calls. It does not run the full router, serve loop or verify transaction. |
| Source-linked authorized four-arm and two-arm target records | Retain actual phase dispatch, registration, completed consumption, numerical differences and resource observations. The prefill build records backend `93f94746…`, matching the `1c511eb6` backend blob before these new hooks. Successful target forwards neither prove a fault path nor qualify current state and lifetime. Repeating them would not fill the new gaps. |

##### Synchronous IQ2 post-submit control

`c/tests/test_qwen36_iq2_terminal.c` uses two 16 KiB-aligned synthetic slabs.
Under `COLI_METAL_LIFETIME_TEST` the selected command encodes a wait on an
unsignalled `MTLSharedEvent` before compute. The submitting thread commits the
real encoded command, observes a committed nonterminal status, and waits for
the fixture to open the gate. The fixture starts unregister on each selected
slab, observes a nonzero lease count at retirement, and verifies no return
or release. After the signal, the existing completion handler observes real
`Completed` and releases the submitted bag. The synchronous waiter then
injects an effective `Error` at the caller status check; the command buffer's
real status remains `Completed`. The case requires exactly one callback with
that real terminal, one release per selected lease, and successful joins.
This is a **completion-status simulation after actual submission/completion**;
it is no evidence that Metal produced `Error`, reset a device or recovered
from a hardware fault.

| Case | Observed result after the injected status | Final engine row dots: CPU / consumed GPU / discarded GPU |
|---|---|---:|
| Dense registered GEMV, `matmul_d` | One GPU lease released; sentinel present at CPU fallback entry; exact CPU recompute | `1 / 0 / 0` |
| Second of two registered GEMVs | One selected lease released; second output remains sentinel, first result discarded; both outputs exactly recomputed | `2 / 0 / 1` |
| Later multi chunk, 65 rows split 64+1 | Two selected leases released; failed chunk does not publish either output, earlier chunk discarded; whole pair exactly recomputed | `130 / 0 / 128` |
| Standalone registered GEMM, 2 rows | One lease released, returns refusal with untouched outputs; no engine completion claimed | `0 / 0 / 0` (backend API only) |

Each engine case required zero final publication before CPU recompute, one
completed operation afterward, cleared pending CPU and zero invalid records.
Discarded work counts only earlier successful results returned to the caller
and subsequently rejected for the whole operation. The simulated failed
command's unconsumed scratch is not counted as completed output rows. Static
weights remain in lifetime throughout; this verifies unregister/drain, not
concurrent unmapping of a target model. No runtime policy or production
arithmetic was changed.

The fixture exited 0 in 0.669 s under the existing native monitor (30 s
watchdog, 500 ms sampling, fixture admission free ≥40% / swap ≤3,400 MiB and
stops at free <20% / swap growth >256 MiB or loss of safety readings). Free
was 78% at baseline, sampled minimum and recovery; swap stayed
1,269.125 MiB. No signal, child survivor or resource stop. One initial runner
invocation stopped before build or launch because the output parent was absent;
the runner now creates it and admits the fixture normally. The frozen binary
hashes still match the master. Evidence is outside Git under
`safety/iq2-terminal-20261204-v1/` in the existing evidence root:

| Artifact | SHA-256 |
|---|---|
| `result.json` | `6c1b4c8860165f74ca0714a46dec9d2b4a29f0505784d705f81408dc04ace8ec` |
| `fixture.log` | `d9ad74d49ef2cae933f9c92a0805410f29462afa28733f77ac3e07f4dddd4a1c` |
| `memory.jsonl` | `63a95d50c341b0189251a8bfec9687ead32c5540989d155800179709fe015336` |
| `backend.o` | `0ed69660f6a605bc496303bbab7d8572756ee07a2bf590d77645dc9dfb2b5b69` |
| `c30e-iq2-terminal` | `6e6687ed45b569f5effddc58bd62a763f34d8a658cd2e1ead7d79ca927bb53a4` |

The manifest includes exact commands, compiler, SDK/OS identity, linked
library names, compiler-discovered non-system dependencies, libomp, tracked
diff from `1c511eb6`, source/object/executable and runtime log hashes. All 57
declared input hashes and eight build/run artifact hashes were rechecked
read-only. SDK/system components are identified by platform/toolchain, not
fully content-hashed. The new files are bound by their source digests and
the committed checkout. A separate normal backend compile succeeded; its
object contained no IQ2 terminal fixture hook symbols. This is reproducible
fixture evidence, not a signed
qualification authority. With separate authorization the reproduction entry
is `python3 c/tools/c30e_e1_terminal_fixture.py --out NEW_PRIVATE_DIRECTORY`;
the evidence review does not require an immediate rerun.

##### Findings versus missing evidence

- **Demonstrated accounting limitation:** total consumed/discarded/CPU work
  is correct in these cases, but the current boolean IQ2 API collapses
  refusal before commit and terminal failure. The same dense path tags
  simulated terminal failure `DISPATCH`; pair/later-chunk wrappers tag
  failure `COMPLETION` even for their previously tested pre-submit refusal.
  The legacy `gpu=2 dispatch-failed=1` in the new log is per-helper progress,
  not consumed row dots. The fixture's command record provides the missing
  attribution for this evidence only. Review a narrowly scoped result/status
  interface or explicit unknown-reason classification plus an independent
  submission/terminal record before making a stronger ledger claim.
- **Source-demonstrated shared concurrency gaps:** `coli_metal_stats` reads
  non-atomic count/byte fields while `slot_register` and new tensor
  publication can update under the same shared admission, which does not
  serialize readers/writers; `stats` also reads when admission was refused.
  This leaves a data race for concurrent calls. `tensor_bytes` dereferences
  the caller's raw handle without pinning it. The async terminal mutex is
  inside a handle either terminal deletes; it cannot make duplicate or
  concurrent terminal calls safe after deletion. A never-consumed handle
  can keep shutdown's admitted-call count nonzero. These findings require
  caller-contract or synchronization review; no runtime crash or occurrence
  in the approved Qwen path was demonstrated.
- **Missing evidence:** the new control covers synchronous caller response
  after a real successful terminal and simulated error. Actual Metal error
  callback behavior, queue/device-loss continuation, and other owner's
  in-flight and fault cases remain unobserved. Do not induce device loss
  to infer this evidence. The independent reviewer should disposition which
  driver-terminal guarantees can be verified by API contract and gated
  injection, and which require a supported fault facility or leave the case
  open. No kernel defect was demonstrated.

##### Finite applicable lifetime checklist

Reachability below is for the approved IQ2 GGUF candidate/configuration, not
all of `COLI_METAL`. Check the exact build and effective flags in any final
evidence pack. Reuse the retained evidence wherever the reviewer accepts the
source and interleaving binding; an uncovered requirement needs an explicit
result or reviewed scope decision.

| Scope and original rows | Objective remaining completion criterion |
|---|---|
| **Target:** registry, process-owned views and copied-slot fallback (2, 3, 7, 9, 27) | Preserve accepted owner approval. Bind resolve/range and registration unwind, full/partial coverage, duplicate/overlap, retired generations and two-joiner drain to current code. For any uncovered path show no early release/read, unrelated registration progress and successful retry on a new generation. Record `matmul_d` and routed gate/up actual CPU fallback, terminal/no-write and discard evidence by shape. Cover remaining eligible failures and CPU fail-closed outcome without false success. No concurrent target close requirement is introduced. |
| **Target/shared:** device queries, backend init/shutdown and IQ2 scratch/admission (1, 4, 7–9) | Reuse admitted `mem_info` closure and IQ2/reinit controls. Cover any remaining active query/dispatch, shutdown and simultaneous reopen interleave with refused new work, drain before invalidation, valid next-generation output and bounded completion. Direct GEMM/profile is shared API evidence; Qwen reaches profiled implementation through GEMV and uses `multi` for gathered batches. |
| **Shared:** tensor accounting, handle/wrap and affine slot lifetime (4a–6, 17–19) | Approve owner and accounting synchronization. Interleave `stats` with publication, destruction and shutdown and require coherent pairs and no reads of dismantled state. Pause a *using* dispatch/bytes query while its actual copied tensor, cached no-copy wrap, or refillable affine slot is retired; verify no stale refill/read, use-after-free, underflow or early drain. Separately bind optional Qwen qpack/affine configuration if in scope; it is not the approved GGUF IQ2 path. |
| **Shared:** old GEMM and generic synchronous MoE; state/copy users and spinner (10, 13–14, 20–21, 23–25) | Reuse applicable old GEMM and sync-MoE tests; close uncovered admitted clamped-MoE interleaving (or obtain an approved exclusion). For retained public copy and persistent-state APIs test the actual owner and consumption boundary under admission closure, including zero-copy/cache cases where reachable. Exercise concurrent spin start/stop/shutdown with no access after teardown and valid reinit. Closed-door refusals and sequential cycles alone do not suffice. |
| **Shared:** async MoE submission and terminals (15–16) | Identify actual adapter callers and approve the exactly-once handle owner and shutdown progress contract. Test begin vs shutdown, pre-submit unwind, completion, abandon and finish-fault, no scatter on abandon/fault, lease retention to terminal, and controlled teardown with an outstanding result. Either prove users serialize terminals and always dispose handles under that contract, or review engineering that enforces safe competing terminals/progress. Keep the existing fixtures scoped to the terminals they actually exercise. |
| **Other architecture / explicit refusal:** fused GLM attention/layer, standalone KV and diagnostic hooks (11–12, 22, 26) | Separate unreachable GLM numerical results from shared lifetime; positive admitted attention/layer races remain open if the backend-wide claim retains these paths. Preserve the failing RMS artifact. Maintain open/closed `kv_write`/`kv_clear` refusal, no host mutation or work submitted. Treat hooks as the method, not runtime coverage. Include uncovered legacy counter access in the shared synchronization audit if retained. |

Every retained row needs exact candidate/source and objective interleaving
evidence (bounded barriers, balanced release, no early free, no deadlock),
or an explicitly approved scope decision. The task does not authorize the
shared concurrency or status interface repairs listed here.

##### Proposed operation-specific numerical acceptance contract

This is for approval before collecting qualification data. Existing limits,
the 256x1 exception and exact batch-one rule remain as written. Proposed
measurements below are not thresholds chosen from the observed divergence.

| Boundary | Proposed contract and evidence |
|---|---|
| IQ2 gate and up, per matrix and output row | Check exact packed bytes, gather indices, activation integer codes and scale bits first. Compare CPU and Metal separately to the integer/high-precision reconstruction for identical operands and separately report quantization error versus the f32 formulation. Keep the approved `1e-5` integer and `0.01` f32 gates and the sole fixture exception. Report absolute and reference-peak normalized maximum by matrix/shape and worst row; specify zero-scale handling (report absolute, no undefined normalized pass), non-finites as failures, and cancellation-sensitive error beside the existing metric. Cover S=1, real gathered S>1, fused matrices and chunk/refusal transitions. |
| Activation, IQ3 down, weighted sum and residual | Compare activation on the same gate/up inputs, validate down against an independent CPU-side IQ3 reference where needed for attribution, and compare reductions on fixed ordered IDs/weights and inputs. Use per-row absolute/scale-normalized max and RMS with explicit rounding/accumulation semantics. Qualify exact residual addition where required. Approve component limits or explicitly retain exactness; a locally exact add cannot accept upstream error. GPU down is not proposed. |
| Reproducibility and discrete routing | Keep the approved byte-exact Metal batch-one/API checks; define repeated-run equality per build, backend, shape, threading and row order for paths that claim reproducibility. Track ordered IDs, unordered membership, weight vectors and ordered pairs independently, with score gap at the selection boundary. If decision parity is required, exact IDs/order and selected tokens are pass conditions, including near ties. If bounded divergence is proposed, approve which discrete outcomes may change; no implication from float errors alone. |
| Model state and outputs | On identical snapshots, prefix, context, layout and sampling state, compare full applicable KV/DeltaNet recurrence/conv and logits at matched semantic checkpoints, across prefill, ordinary decode, verify and continuation. Report per-layer/type max abs, normalized max, RMS/tails, full logit/token decisions and teacher-forced NLL, including narrow margins and reuse. Set reference, normalization floors and approved limits beforehand. Use independent component oracles and matched pinned runs as references for different questions; CPU runtime is not mathematical ground truth. Existing sparse samples/hashes locate differences but do not fill this gate. |
| Exact transaction invariants | One committed prefix and logical state generation; exact row/position metadata, ownership and accepted-token order, no writes or reachability from rejected/uncommitted rows, and exactly-once publication or an explicit failure. Rollback restores captured bytes/metadata wherever the implementation claims exact snapshot restoration; compare the surviving forward values with the ordinary reference under the separately approved numerical policy. Validate acceptance and multiple rejection depths, repeated verify/rollback, and following continuation without changing the safety gate. |

**Policy alternatives for review:**

- **Deterministic arithmetic:** require a common defined reduction,
  rounding, packing and ordering semantics where cross-backend bitwise
  equality is required. Still test full forward/state and transaction
  behavior; reproducible arithmetic may change cost and does not itself
  validate model quality. Any kernel changes need review.
- **Backend pinning:** qualify each permitted session path and shape family
  separately. Explicitly define refused/faulted work (fail closed or restore
  a validated checkpoint and replay under an approved path). A nominal
  pin with silent fallback or verify switching is not a pin. Pinning alone
  cannot waive state or verify obligations.
- **Bounded heterogeneous execution:** approve exact handoff boundaries and
  initial-state provenance, error/decision budgets and fallback semantics.
  Test both directions, repeated switches, prefill/decode/verify and
  recovery against the approved references, with exact transaction
  invariants. Until that evidence exists, alternation is unqualified.

**Scope proposal for review:** An observation mission based on CPU and
qualified target IQ2 gate/up in prefill, decode and applicable verify can
record truthful logical CPU work, unavailable paths and actual GPU
participation without enabling standalone GPU KV, D5 IQ3 down, GLM fused
attention/layer, generic async/clamped MoE, optional qpack/affine and training,
or spinner/residency/hazard-policy variants. Keep the existing KV refusal,
IQ3 CPU down and speculation gate. For any additional exclusion require
independent confirmation of actual non-reachability or an enforceable
disabled profile, a negative control proving no submission and correct
CPU fallback/refusal, and a recorded disposition of shared safety
obligations and other adapters. No exclusion is adopted here. In particular
neither disabled operations nor narrower observation waive target
KV/DeltaNet, speculative state, required D1–D4, C30d/privacy or evidence gates.
Stop for independent review of these decisions. **E1 remains unqualified.**

#### E1 engineering and scope decision proposal

**Review base: `41cdcd15`.** This is a source and evidence review. Approving
the four bounded terminal controls does not qualify a device-error terminal
or queue/device-loss recovery. The proposals below change no interface,
counter, exclusion, threshold or policy. No fixture or model was run for
this decision review.

##### A. One execution outcome record

Today `coli_metal_iq2_xxs_gemv[_profile]`, `gemm` and `multi` return `int`.
The same `0` covers admission, arguments, range/resolve or resource
refusals, and a waited command that did not return `Completed`. A successful
return follows the host copy/scatter; it does not attest that the caller
selected that output. In `c/qwen36.c` the pair and chunk helpers may
receive earlier successful returns then recompute the whole operation.
The existing E1 `gpu_completed_rows` field in those paths counts earlier
**returned** rows. `q36_e1_iq2_record_matrices` currently records successful
GPU selection at helper return; the gate/up loops actually read the buffers
later during activation, and `g_q36_iq2_gu_matrices_read` includes CPU reads
and has different units. `q36_e1_iq2_cpu_done` already defers CPU completion
until the caller can attest it. Retain these counters and their historical
interpretation; neither the return flag nor a legacy label establishes a
command's lifecycle.

**Smallest interface proposal.** Use one C-compatible value returned by
private IQ2 entry points shared with the existing boolean wrappers. GEMV and
profiled GEMV keep one implementation; standalone GEMM and multi keep their
existing encode/wait paths. Keep public symbols, arguments, timing and
`int` semantics: return `1` only when the call published its complete
result, `0` otherwise. No thread-local “last error,” extra wait, completion
handler, status query on a second path, or independent backend ledger.
Populate the value at the existing boundaries on the submitting thread:

| Fact | Proposed representation and witness |
|---|---|
| CPU-only, ineligible or refused before submission | Caller records not requested/ineligible when no backend call occurred. Backend returns `not submitted` with a bounded reason for a known early return (admission, invalid shape/alias, unresolved range, scratch, command/encoder setup). A reason is not inferred from a later fallback. |
| Command actually submitted | `commit returned` after `[cb commit]` on the real encoded buffer; record this as one submission, not an inference from eligibility or positive GPU time. This proves transfer to Metal's command lifecycle, not kernel execution or scheduling. |
| Terminal | Snapshot `cb.status` after the existing wait: `Completed`, `Error`, or unknown/unexpected. Preserve observed status separately from any test override at the caller decision; the accepted fixture is `Completed` with simulated effective error and no publication. A real `Error` does not prove zero partial device execution or a reset. |
| Publication | `published` only after all requested host output slices finish copying. A known pre-copy failure records no publication; unknown/interrupted evidence is not zero. Current synchronous primitives have a full-call publication contract; do not infer it for a different API. |
| Consumption and discard | The logical owner accounts for the selected slice at its existing first read/acceptance boundary: e.g. activation input or dense projection handed to its consumer. A returned slice superseded by full CPU fallback is discarded, even if it remains in scratch temporarily. Report published-but-unresolved if neither outcome is observed. A later speculative rollback is a separate state disposition; it does not undo a projection's past consumption. |
| CPU recompute | Record intent separately from successful completion/reuse. Finalize only after the full successful CPU result at the existing `cpu_done` boundary; a CPU-only operation is not recompute. Failed/interrupted CPU cannot count as a successful projection. Capture the phase on operation entry and carry it to finalization rather than recovering it from whichever phase is active later. |
| Unknown/unobservable | Represent explicitly per stage, including an opaque boolean-only caller, incomplete trace or missing terminal/consumer. `unknown` does not imply unsubmitted, error, successful output, or a zero-work observation. Keep contradictions/overflow invalid and missing required qualification evidence incomplete. |

The value can be small: submission enum, observed terminal enum,
publication enum and reason; test-only effective failure is tagged
separately. The caller already knows the attempted shape, slices and phase.
Feed that value into the **one** operation record/validator evolved from
`c/c30e_e1_iq2_accounting.h` and the existing pending/finalization path. The
wrapper maps its publication flag to the original boolean. Update the
operation's disposition where buffers are consumed or superseded, and
derive versioned summaries at the same finalization point. Leave legacy
C30d/perf, expert `gpu`/fallback and verbose matrix counters alone; preserve
the old E1 report schema when reading historical evidence. Label any v2
consumption counter explicitly and do not retrofit historical helper-return
records as measured reads. A future E2 sink can project the same facts with
operation/command identity and timestamps; no event queue, observer, or
separate counter set is proposed for E1.

**Units and checks.** Count phases and logical operations separately from
command buffers, matrices, and output-row dot products. A command's covered
units are checked `sum(S_i × O_i)` for its matrices (or `M × S × O` for
equal shapes); a logical operation's demanded units count its distinct
output slices once. Count a retry/new command as physical attempt work,
without increasing logical demand. Include slice identity or prove disjoint
pair/chunk ranges; E1 cannot sum overlapping attempts as unique work.
For complete observed records, reconcile as follows:

- Submitted commands partition into `Completed`, `Error`, and
  unresolved/unknown terminal. Pre-submit refusals are separate. There is
  no terminal or publication for a known unsubmitted command. Count a
  completed command's covered units as **successfully completed** work;
  error/unknown attempted geometry is reported separately, without
  estimating partial dots.
- Successfully completed units partition into published and completed
  but unpublished (keep a separate unresolved bin if publication is
  unobservable). Published units partition into consumed, discarded,
  and unresolved. All complete-case sums reconcile at the same scope;
  no discarded published unit is also consumed. In a missing-data case
  retain known lower counts and the unresolved remainder, not a false
  equality of just the known bins.
- At successful logical finalization, unique selected GPU plus selected
  CPU units equal demand, with no overlap; for current IQ2 whole-op
  fallback GPU selected is zero and confirmed CPU recompute equals
  demand. A failed logical outcome publishes no success; it may still
  have submitted/completed/discarded work. The current pending CPU record
  cannot substitute for a terminal/unknown operation record on interruption.

**Minimum validation before adoption.** Reuse pre-submit pair/chunk, CPU
allocation/abort and four `41cdcd15` post-submit controls. In the new
contract the latter additionally account for *completed but unpublished*
units of `1, 1, 2, 2` respectively (unchanged discarded published units
`0, 1, 128, 0`); those are expected v2 outputs, not already emitted by the
fixtures. Add one all-success consumer control, one known terminal-error
classification control (typed status mapping without claiming a device
fault), and an unknown/missing-observation and overflow table case. Require
old boolean/sentinel, timing and historical counter behavior on the same
cases. No real device fault is assumed or to be provoked.

##### B. Narrow synchronization and caller contracts

| Surface at `41cdcd15` | Smallest correction proposed for review |
|---|---|
| `g_tensor_count/g_tensor_bytes`: `stats` versus generic/affine/IQ2 handle publication, affine slot registration, destruction and shutdown reset in `c/backend_metal.mm` | One small metadata mutex around every paired add/remove/reset/read. Compute byte charges and query Metal outside it; never hold it across encode, wait, memory copy, scatter, owner drain, admission acquisition or lock a second stats domain under it. Snapshot count and bytes together; two atomics alone allow torn pairs. Preserve count/byte units (QT weight-only vs affine total vs slot) and document closing/reset observations; either take a counter-only snapshot during closing or return an explicit unavailable result via a new internal helper. Do not read device state on refused admission. |
| Old handles and reset | The source permits `shutdown` to zero the pair and later free/unregister to subtract from unsigned totals; a mutex alone does not address that case. Confirm all owners drain before reset, or attach a generation to counted handles and ignore retired-generation decrements under the metadata lock while still honoring the documented resource destruction contract. Do not saturate away an invalid current-generation decrement. This does not by itself permit dispatch with a stale handle. |
| Fused attention/layer counts and latency (`coli_metal_attn_counts/lat`) | Plain readers and writers share no counter lock. Take timestamps locally, then serialize just the related adds and snapshot in a small attention stats domain. Keep legacy getters; separately invoked getters need not represent the same instant. A combined internal snapshot can copy all related fields in one lock if a consumer needs both. |
| Generic MoE timing and residency stats | MoE count/timing reads and updates already use `g_moe_stats_mtx`; no new broad lock. Capture Metal timestamps outside that lock if adjusting the snapshot path. `g_t_resset_flush` and `g_resset_enabled` have unsynchronized reporting; for retained use, bind availability reads to lifecycle admission and pair the timing read/add with the appropriate narrow mutex, with reset/flag publication ordered. Distinguish query protection from registration/remove/shutdown reachability when the residency set is enabled. |
| Qwen E1 phase and totals | Atomically incrementing a row count does not snapshot an operation's multiple fields. Current forward/serve loop serializes the accounting owner; TLS pending is one operation on that caller, and workers run inside kernels. Keep operation-local records and snapshot after caller settlement or through the same narrow snapshot discipline if another reader is added. Do not impose a lock around the model forward. Do not offer live coherent totals from separate atomic loads. |

**Ownership follows the callers.** Qwen CLI/serve keeps a process-owned
model. `QW.gq`, `gq_metal_len` and `iq2_metal` are distinct backing and
resident-handle lifetimes; `matmul_d` takes the registered owner hold across
Metal and CPU, and `qw_free` frees the resident handle before unregister/free.
Routed slots use their existing owner lifetime; process-global mapped expert
views are not freed at request boundaries. Keep the approved serial
forward/serve boundary and initialization unwind. The optional copied IQ2
tensor path (`gemv_profile` with `tp` and no resolved slab) **can** publish
into the shared count even for Qwen code; this is an infrastructure
obligation, although neither concurrent `stats` nor concurrent CLI/serve
close was demonstrated there. The current Qwen dispatcher does not use
`tensor_bytes`, `coli_metal_stats`, fused GLM counter getters or async MoE;
its sampled `mem_info` uses admitted device lifetime.

The public `tensor_bytes` returns weight payload bytes by dereferencing a
borrowed raw handle; current callers found are focused tests with live
handles. Shared admission cannot rescue a pointer already freed before
entry. Require the owner to serialize pointer acquisition/publication of
`*tp`, queries/use and free; any claimed supported concurrent free needs
protection starting **before** a raw pointer is acquired. Same contract for
refillable slots, with the extra owner duty to avoid refill while in use.
Optional qpack's `qq_matmul` uses a slot synchronously; `qq_teardown`
unregisters before freeing its blob, and Qwen registers `qq_close` at
process exit. This is a serial store/owner protocol, not backend protection
for a concurrent refill or close.
Qwen Segment/Edge have explicit destruction entry points in `qwen36.c`
and advertise CPU; their standard `SEGMENT_CPU_CFLAGS` strip Metal.
The Segment runtime rejects engine close with live sessions, and the
Qwen Segment run lock serializes installing session state into its model.
Neither the CPU adapter contract nor the approved CLI/serve ownership
decision proves safety for hypothetical Metal-enabled adapter builds.

`backend_metal.h` already requires exactly one async terminal, no concurrent
terminals and no use afterward. `colibri.c`'s resident MoE path keeps local
`mh` across miss I/O then calls `end` and clears it; `inkling.c` keeps a
local shared handle through routed work, and its last-round handle ends
before reuse. On those ordinary paths there is one terminal owner; audit
early exits/cancellation for `abandon` before claiming shutdown progress.
The abandon callers found in the current tree are tests; neither production
caller above uses it.
The callback owns slab leases until terminal; the handle owns the admission
count until `end/abandon`. A lost handle can block shutdown, and the
terminal mutex cannot support callers violating the consume-once contract.
No need to redesign handles for Qwen IQ2. If other adapters need cancellation,
require a scoped owner cleanup/terminal rule first; competing terminals or
orphan recovery would need their own reviewed contract and implementation.

**Acceptance for the narrow correction:** deterministic paused publication,
free, shutdown/reopen and snapshot controls must produce only reachable
paired values, no stale-generation subtraction, no over/underflow or
state use after retirement. Include different live sizes to detect torn
pairs and show unrelated admitted work progresses while a snapshot or
retirement is coordinated. Review access/lock ordering for *all* read,
update and reset sites; use a race detector where supported as supplementary
evidence. Preserve public units and the existing ownership boundary.

##### C. Minimum enforceable Qwen IQ2 profile

Propose one named build/launch evidence profile, with matching CPU reference
and Metal-enabled arms: hash-bound native `qwen36` CLI/serve, exact previously
identified text GGUF/snapshot and formats, no adapter loader or alternate
device tier, an allowlisted effective environment rather than inherited
settings, and explicit registration and dispatch evidence. Metal uses
`COLI_METAL_IQ2_XXS=1`, `COLI_METAL_IQ2_ZC_REG=1`, `Q36_GQ_ZC=1`,
`COLI_METAL_IQ2_XXS_BATCH=1`, `COLI_METAL_IQ2_FUSE_GU=0`; CPU requests no
Metal IQ2. Keep `Q36_EXP_I8` off, f16 CPU KV, standard router policy,
fixed threads and modes for matched measurements. For an ordinary paired
observation explicitly disable lookup and MTP in both arms; separate CPU
or controlled verify fixtures from that profile. Bind layout, context,
sampling and cold/reuse status in evidence rather than treating one frozen
prefix as a serving workload. Missing identity, forbidden overrides or an
unexpected path fail profile admission or invalidate the arm. In particular
`gguf_zc_init` can turn a requested map into copied experts on failure:
the proposed **Metal observation arm** requires effective successful
mapping/registration; correct safe CPU fallback or early failure is still
required, but this alternative run is not a positive mapped Metal arm.

Required are D1 bounded registration and leases, D2 chunked gathered IQ2
gate/up and D3 `multi` for ready matrices in gathered batches, D4 format
and range guards with CPU fallback, ordinary single-row IQ2 GEMV and any
eligible dense `matmul_d` path, phase-aware terminal/consumption evidence,
CPU router/activation/down/residual, KV and DeltaNet state, and CLI/serve
ownership and cleanup. Transitive shared infrastructure includes Metal
device/queue/pipeline initialization, stock resource tracking, admission,
range resolution/owner and completion leases, IQ2 scratch and handle
publication, shared retire/drain/reinit, coherent telemetry and host output
consumption. Current init compiles and in places **requires** unrelated
pipelines (training, MoE and attention among them); excluding their
dispatches does not remove their init/failure dependency or waive a shared
race. Keep the existing speculation safety gate. Controlled verify
evidence remains mandatory where applicable; validating the normal gate's
refusal is separate from existing diagnostic-only verify hooks and CPU
transaction coverage.

| Proposed exclusion or restriction | Source-backed reachability and smallest negative control for review |
|---|---|
| Standalone GPU KV write/clear; GPU down for the target tensor formats | `backend_metal.mm` KV entry points unconditionally refuse. Reuse open/closed `kv-refusal` with unchanged input/cache bytes and no submission. `moe_gq_decode` has a native IQ2 down branch if `hd==GQ_IQ2_XXS`; target down inventory is other types. Bind exact per-layer target formats; one synthetic ineligible down reaching the caller must complete on CPU with no IQ2 command for that projection. D5 remains separately deferred. |
| Optional qpack/affine, other device tiers, and Metal-enabled adapter variants | Normal `METAL=1` Makefile includes qpack, but `main` opens it only for nonempty `QWEN36_QPACK`; `qwen36_qpack.c` then registers refillable slots and reaches affine. Prohibit the container override; prefer a bound profile build without those objects/macros, or test manifest rejection of a nonempty override before launch and a synthetic ordinary GGUF dispatch with zero affine/slot submissions. Build without CUDA/Vulkan tiers and Segment/Edge adaptation; check feature flags/linkage and reject injected tier/adapter settings before any engine. CPU adapters with different ownership remain outside this profile. |
| Fused GLM attention/layer; generic synchronous/clamped/async MoE; standalone GPU top-k, elementwise/KDA and training | No Qwen IQ2 CLI/serve invocation to these entry points in `qwen36.c`; GLM fused shapes also mismatch the target. `colibri.c`/`inkling.c` async callers are separate executables. Bind the source call graph including the exact linked units, then use one instrumented synthetic Qwen routed/state step with **positive** IQ2 and zero excluded dispatches, and reject a different executable/configuration. Do not call an unsafe excluded shader as a negative test. Retain shared admission/owner and init contracts. |
| Spinner, residency-set and untracked hazard variants | Spinner start is a `colibri.c` opt-in call, absent from Qwen; `backend_metal.mm:init` reads `COLI_METAL_RESSET` and `COLI_METAL_UNTRACKED` and those can affect a Qwen process at initialization. Bind fresh process and deny all three toggles; injected flag rejection plus one init/dispatch record showing no spinner, no attached residency set, tracked options and ordinary completion is sufficient for this profile. Do not infer flag inactivity from zero IQ2 work. |
| Fused all-ready S=1 layer path, alternative expert int8/cache routing, copied expert modes | `q36_iq2_fuse_gu_on` controls the optional layer-wide branch; turning it off leaves gathered `multi` intact. Assert a synthetic S=1 uses expected GEMV path and S>1 uses `multi`, with batch-off as explicit refusal/fallback control. Deny `Q36_EXP_I8`, alternate routing and force-backend overrides, attest effective branch; exercise synthetic mapping/registration failure and require no positive mapped-GPU claim. The reachable `QW` copied-tensor fallback/lifetime is **not** excluded. If the original D3 obligation is interpreted to require the layer-wide branch, this narrower profile needs explicit approval and cannot close that row on its own. |
| Normal Metal lookup/MTP verify and diagnostic force hooks in the observation executable | `q36_spec_begin` gates both draft families when applicable native IQ2 experts are active; `tf_nll` has separate `C30E_FIRST_DIVERGENCE` verify/force controls. Bind a no-force observation build/launch and use a synthetic spec initialization with both requests to prove refusal/zero verify work while ordinary IQ2 stays available. Keep isolated controlled verify evidence separately identified; CPU KV/DeltaNet, speculative numerical equivalence, acceptance, rejection and continuation remain unresolved requirements. |

These controls are proposals or reuse of named existing evidence, not new
test results. Exclusions must be enforceable for the bound configuration
and explicitly approved; none discharge a defect reachable through retained
shared infrastructure. C30d 19-region compatibility, privacy, admission,
cleanup and independent sign-off remain open as documented.
The standalone IQ2 GEMM API need not be invoked by this Qwen profile
(`qwen36.c` invokes GEMV and multi); confirm zero standalone GEMM calls in
the positive synthetic step. Its batched shader and its scratch and
completion contracts remain relevant to the retained path. Keep its
standalone terminal control in the evidence.

##### D. Numerical decision matrix (proposed, no limits adopted)

Freeze model, input/seed, initial snapshot, build/flags, KV representation,
thread count and effective paths before comparison. Use one row/phase/slice
identity convention. Require complete matched evidence and finite values
throughout. `max_norm` in the retained kernel test is
`max|actual−ref| / (max|ref| + 1e-12)`; preserve that exact definition and
its case granularity. Report max absolute and normalized RMS too, especially
near zero. Oracle accuracy, same-profile reproducibility, model equivalence
and transaction correctness have independent pass/fail decisions.

| Gate and finite cases | Candidate limit and rationale | Reuse / genuinely missing |
|---|---|---|
| **Mathematical IQ2:** registered and copied S=1, S=2 and 64, 65/128 API refusal, 65-row engine split, distinct matrices/mixed or unresolved inputs; evaluate gate and up separately. Include actual gathered target shape from the archived capture. | Retain `≤1e-5` against integer reference and `≤0.01` against f32, with only the approved 256x1 exception (integer/f32 baseline `[0.01191,0.01193]`; GPU/f32 no more than that baseline plus `1e-5`), exact batch-one legacy/API identity, untouched sentinels on refusal. Compare both backends to exact packed-input integer reconstruction plus high precision scales independently; report f32 quantization separately. The cancellation-aware bound in the oracle is diagnostic, not another pass threshold. | Reuse retained shape/refusal, target-size synthetic oracle and actual gathered gate/up artifacts; bind them to candidate/format/shape. Only uncovered shape/format/negative cases or unresolved source deltas need fresh bounded controls. No repeated target capture. |
| **Mathematical propagation components:** SwiGLU, CPU IQ3 down, ordered routed sum and residual, with fixed captured inputs and a zero/cancellation case. | For residual with identical operands require the specified rounded add exactly; for a fixed conventional FP32 weighted sum, candidate absolute bound `γ_(2K) × sum(abs(w_i d_i))`, `γ_n=n·2^-24/(1−n·2^-24)`, plus independent reference-evaluation uncertainty. This only applies to the stated finite normal multiply/add sequence with no overflow/underflow or changed inputs (validate order/FMA/precision first); near cancellation report absolute error. Use an independent IQ3 quantized-input reference and an explicit `expf`/activation error model before setting their nonzero limits; the IQ2 limit is not transferable. | Reuse captured residual exact addition and routed double-reference comparisons as controls. Missing independent down and activation arithmetic/reference where a component contract or attribution is claimed; bounded offline/synthetic evidence can answer that, without a full model intervention. |
| **Pinned reproducibility:** two identical executions per backend/configuration of ordinary prefill and decode; compare contiguous vs batched verify on *that* backend separately. Include one cold prefix and one matched reuse boundary; include first post-settlement continuation. | Propose zero mismatching bytes for any path advertised as reproducible: exact packed inputs, ordered routes/weights, full logits/live state and tokens with all determinism controls fixed. Comparing different row shapes is a different requirement; do not infer its pass from two equal executions of one shape. No claim beyond the frozen configuration. | Reuse exact API batch-one evidence and same-backend synthetic equality, historical repeated Metal token trace and one settled rejection comparison. No complete repeated matching full output/state evidence across both pinned profiles and the supported phases. |
| **Heterogeneous/runtime acceptability:** pinned CPU, pinned Metal, CPU→Metal, Metal→CPU and alternating/recovery schedules from the same checkpoint; test one prefill→decode boundary, one middle-decode boundary, and a separately controlled verify boundary if proposed for switching. Include cold and reuse checkpoints, near router/token margins and a context/reuse boundary up to the proposed supported envelope. | First review a strict compatibility option: zero changed committed token decisions and, if routing reproducibility is required, zero ordered-ID differences with separately reported membership and weight differences. For approximate mode report full-logit `L∞`, per-token NLL change, margin-conditioned changes and per-layer/type `L∞` and relative RMS of live K/V, recurrence and conv. With a pre-approved uniform logit error `ε`, a reference gap `>2ε` guarantees preserved ordering and per-token NLL displacement is `≤2ε` on the same teacher-forced token; analogous score gaps apply to fixed top-k boundary. This is a derived gate for a chosen budget, not justification for any numerical value of `ε`. No generic model-state epsilon is supported. | Existing fixed-prefix evidence already fails a zero top-choice cross-backend requirement (2/30 differs); no full logits/state or controlled mixed-schedule proof. Full aligned state/output measurements and approved budgets would be needed under separate authorization. Skip heterogeneous execution tests if it is not proposed, without waiving any existing CPU/Metal target output/state obligation. |
| **Exact speculative transaction:** no-draft control, all accepted, zero drafts accepted, each interior retained depth through the declared maximum (exercise each allowed draft length on a bounded state fixture), consecutive reject/accept and following ordinary steps; include CPU and applicable controlled Metal paths. | Zero wrong committed tokens, rows, positions, generations, RNG/metadata where used, stale reachable rejected state or multiple publications. Byte-exact restoration where snapshot copy claims it; discarded physical scratch space need not be zero if it is unreachable and safe to reuse. Separately compare surviving forward values before rollback and after settlement to ordinary execution of the same accepted prefix under the approved pinned/numerical contract. | Reuse position-34 settled reject evidence and historical CPU acceptance/Metal mismatch as controls. Missing depths, repeated transactions, acceptance with subsequent ordinary continuation, full retained state and exact restoration evidence for the proposed profile. The normal Metal speculation gate stays in place. |

For the transaction table, `Q36_SPEC_ROWS=8` permits up to seven drafts.
The exhaustive bounded state fixture has 35 `(drafts, accepted drafts)`
combinations for lengths 1–7 plus the no-draft case, and a repeated
reject→accept sequence. If the approved profile declares a smaller maximum,
use the corresponding subset and prove refusal above it. The target
qualification pack should bind at least two independently selected prefixes
(a clear-margin case and a boundary/near-margin case), one cold and one
logical reuse checkpoint and the proposed upper-context checkpoint before
execution. A pinned pair is the baseline for each permitted switch schedule;
the 35-case transaction enumeration belongs to the bounded fixture, not to
35 model loads. An unexplored phase or state layout is outside any resulting
claim unless separately covered.

**Choice required before model measurements:** decide deterministic arithmetic
with an exact operation/decision contract, pinned families with an explicit
failure/restore policy, or bounded heterogeneous execution with approved
quality and state budgets. For a nonzero model budget, fix the allowed
application-level loss first (decision/NLL degradation and state impact),
derive logit limits from that budget where possible, define state limits
against declared reference/precision and validated continuation sensitivity,
then freeze margins, checkpoint corpus, context bounds and pass criteria
before a held-out comparison. Maxima and tail metrics both matter; averages
must not mask a failing exact transaction or decision gate. The present
traces are evidence of discrepancies, not calibration for permissive limits.
If no justified nonzero budget can be approved, leave that option blocked
and use the strict proposal for review; do not silently label it passed.

**Requested independent disposition:** approve or revise the private typed
result and narrow stats locking/generation approach before code changes;
accept or reject each exclusion with its negative control; choose and
approve the numerical/reference policy before new target measurements.
**E1 remains unqualified.** No E2, C31 or Hy4 implementation.

#### E1 bounded implementation checkpoint

**Review scope (2026-12-04, based on `2edc1be3`):** The accepted proposal
authorized only bounded engineering and isolated fixtures. The changed
sources are `c/c30e_e1_iq2_result.h`, `c/c30e_e1_iq2_accounting.h`,
`c/backend_metal.mm`, `c/backend_metal.h`, `c/qwen36.c`, the three focused
Qwen fixtures, `c/tools/c30e_e1_terminal_fixture.py` and the offline
profile gate/test. There was no target load, service run, arithmetic change,
new numerical tolerance, normal verify enablement or E2 implementation.
The earlier `2edc1be3` proposal and historical counter/evidence schemas
are unchanged as historical records; the v2 counters are additive.

**A — outcome/result contract.** Private C-compatible `ColiIq2Result`
observations now share the actual synchronous GEMV/profile, GEMM and multi
encode/wait/copy paths with the unchanged public boolean wrappers. The
submitting thread stamps a submission **after** `[cb commit]`, separately
classifies `cb.status` after the existing wait and the test-only effective
Error, then marks full-call publication **after** the last host copy. A
pre-submit refusal has a distinct reason and no terminal/publication. A
post-submit non-Completed status leaves the host output untouched; the
actual `Error` classification table is synthetic and does not claim an
observed device fault. The four terminal controls still observe *real
Completed* plus injected *effective Error*. No extra wait, callback, GPU
state mutation or public ABI change was introduced.

The one v2 logical operation carries phase captured at entry, bounded
explicit command observations and pointer/length/command-index output
slices. Publication rejects overlapping slices; consumption marks slices
only at `matmul_d`'s final handoff or the gate/up/down activation/selection
boundary, not at helper return. A whole-operation CPU recompute discards
published GPU slices and finalizes only at the existing successful CPU
completion point. CPU-only/ineligible branches distinguish no submission
from an attempted fallback. Physical submitted and completed units,
published, completed-unpublished, discarded, consumed, CPU-done and unknown
are separate checked bins. A missing submission or terminal/publication
observation remains unknown; overflow or contradictory evidence increments
an invalid observer count rather than publishing success. On an observer
capacity/validation failure, the record is dropped and marked invalid;
the production computation continues. The legacy E1, C30d and verbose
helper-return counters retain their original units/meaning. The opt-in
`[qwen36 c30e-e1-iq2-v2]` line is a **new** schema and cannot be projected
backward onto older logs.

| Bounded control | Objective result and limits |
|---|---|
| Monitored terminal fixture, `/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-terminal-outcome-20261204-v8/` | **PASS:** all four historical lines unchanged. Dense, second GEMV and later 65-row multi each retain exactly one injected effective failure; CPU selected dots `1,2,130`, published-discarded dots `0,1,128`, completed-but-unpublished dots `1,1,2`. Standalone GEMM's public API returns `0` with unchanged sentinel and no Qwen operation record; its terminal hook observes one submitted/Completed/unpublished command. Additional real-success dense, typed GEMV, GEMM and multi exercise publication/boolean parity; GEMM and multi outputs are byte-identical to their corresponding public wrappers. A table asserts actual Error versus injected Error, unknown submission/terminal/publication, overflow, and overlap rejection. These are synthetic status classifications, not induced Metal device errors. |
| Monitored pre-submit pair/chunk fixture, `/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-pre-submit-outcome-20261204-v3/` | **PASS:** second-GEMV and later-chunk refusals have no submitted second command; earlier returned work is published then discarded. CPU outputs byte-match reference (`2` and `130` CPU dots); retained legacy discarded `1` and `128`. The final success remains unconsumed at helper return and is explicitly accepted by the fixture before comparison. |
| Monitored dense owner/refusal fixture, `/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-dense-refusal-outcome-20261204-v2/` | **PASS:** registered owner survives a pre-submit refusal through CPU fallback and concurrent free waits for its hold. V2 submitted/completed/discarded are zero for that attempt; CPU completion is confirmed. |
| Metadata interleavings inside the terminal fixture | **PASS:** a concurrent reader sees only paired `(count,bytes)` values for 0, one 16 KiB slot, one 32 KiB slot or both; 32 register/unregister rounds finish. A live old-generation slot followed by shutdown/reinit and new registration cannot subtract the new total; no metadata underflow. The older pending-command retire/independent-registration controls remain in the same fixture. This is not a general raw-pointer concurrent-close license. |
| Static production-build checks and offline profile negative controls | **PASS:** non-test Metal `backend_metal.mm` compile and Qwen `-fsyntax-only` compile. The profile's pure synthetic test rejects 12 build/launch deviations and six effective-path deviations; no engine, model or service starts. These are config-validator controls, **not** actual Qwen path proof. |

Every monitored run above had `valid=true`, exit `0`, no monitor stop,
cleanup signal or surviving child, minimum sampled free `78%`, swap peak
`1205.125 MiB` and zero sampled swap growth. The build/source/input hashes,
command, immutable result, logs and memory observations are in each private
directory. Checks use the approved fixture admission `free≥40%`,
`swap≤3400 MiB`, stop `free<20%`, `swap growth>256 MiB` and 30-second
timeout. All three final runs' admission samples were `78%` free. Source
patches bind the then-uncommitted tree; independent
review should reconcile them with this committed checkpoint.

**B — narrow synchronization.** One metadata mutex owns paired
`g_tensor_count/g_tensor_bytes` add/remove/reset/read, with counted handle
generation on QT, copied IQ2, affine and slot buffers. Shutdown changes
generation after admission drain; a later old-generation free cannot
underflow new totals. No metadata lock covers Metal encode/wait/copy, idle
wait, owner drain or another stats mutex. Fused-attention count/timing
add/read uses a separate narrow lock with timestamps captured outside it;
separate legacy getters still represent different instants. The residency
flush counter is locked, and its getter holds lifecycle admission before
reading the availability flag. MoE's existing counter mutex is retained.
No async-handle contract changed. Remaining limitations: raw
`tensor_bytes`/handle pointers require caller synchronization *before*
acquisition; retained generic async handles still depend on exactly one
terminal and can block shutdown if orphaned; hypothetical Metal-enabled
Segment/Edge variants are not covered; neither a real device fault nor
concurrent production model destruction was exercised. A race detector
and broader publication/free interleavings remain supplementary work for
independent review.

**C — enforceable configuration, not a profile sign-off.**
`c/tools/c30e_e1_observation_profile.py --check-only --spec <json>` can
only check a hash-bound binary, stated snapshot digest/layout, exact
allowlisted *effective* environment and declared build capabilities. It
has **no execution option** and does not open a model. The companion
synthetic test refuses nonempty `QWEN36_QPACK`, CUDA/Vulkan and adapter
builds, fused GU, residency/untracked variants, `Q36_EXP_I8`, f32 KV,
lookup/MTP and diagnostic-force overrides, missing D3 or changed binary.
Normal Metal Makefile linkage **includes** qpack, so a linked qpack build
requires an independently bound no-override/zero-affine-dispatch proof;
an unlinked profile is only a preferred alternative, not the claimed
stock build. The validator checks D1–D4 and shared admission/retirement,
metadata and CPU KV capabilities as retained requirements. A synthetic
effective-routing table refuses absent mapping, missing positive
GEMV/gathered multi, missing consumption, GPU KV, affine dispatch and
unbound events. **No actual target runtime routing was measured.** A
self-asserted manifest is not authenticated evidence. Build/link, mapping,
command and dispatch events must be captured and independently checked
under a separately authorized run before this becomes an observation
profile. Excluding the optional *layer-wide* fused GU dispatch while
retaining gathered D3 multi still needs explicit interpretation/approval
if original D3 requires both; do not mark that original row discharged.
Standalone GPU KV stays disabled, down D5 deferred, and normal Metal
speculation safety gate retained. Shared pipeline initialization and all
retained dependencies remain in scope.

**D — smallest remaining numerical procedure, NOT executed.** Preserve
the current integer `max_norm≤1e-5`, f32 `≤0.01`, byte-exact batch-one
API result and the sole 256x1 exception; do not reinterpret an oracle
envelope as model acceptance. Reuse the hash-bound layer-0 actual packed
gate/up oracle and prior bounded API fixture rather than reloading the
target. After approving a strict or justified nonzero **model-level**
policy, pre-register two independent prefixes (one clear-margin and one
near-boundary), one cold and one matched reuse checkpoint, declared context
ceiling, fixed build, KV representation, thread count and branch settings.
Under **separate** target-run authorization, compare repeated pinned CPU
and pinned Metal full logits, routes and complete live KV/DeltaNet state
at first prefill, first decode, a later decode and first post-transaction
continuation. Use a bounded state fixture to enumerate the seven-draft
rollback depths (35 `(length,accepted)` cases plus no-draft and a repeated
reject/accept); only run controlled verify on a separately approved isolated
path and keep the normal safety gate. Heterogeneous CPU→Metal,
Metal→CPU or alternating schedules are **not enabled** and require a
separate acceptance policy and authorization. Existing fixed-prefix
cross-backend evidence already **fails strict zero changed top choice**
(`2/30`) and differs in ordered IDs (`1061/1480`) and membership
(`562/1480`); no new tolerance or causal cure follows. A single
position-34 settled rejection does not qualify full state or all depths.

**Independent decisions before E1 closeout:** verify the v2 per-command
and per-slice schema and overflow/unknown behavior against retained
callers; accept or revise the narrow lifetime/snapshot contract and
remaining async/raw-pointer limitations; explicitly decide each profile
exclusion including D3 layer-wide fusion and qpack linkage; select and
approve numerical/reference and strict-versus-bounded model policy; then
authorize any necessary target measurements under the original target
safety gates. C30d 19-region/privacy evidence, actual device-error
behavior, additional speculative state and final independent
qualification remain open. **E1 remains unqualified. No E2, C31 or Hy4.**

#### E1 focused V2 closeout and executable checklist

**Review base `1047d823`; scope:** source/fixture corrections only. This
checkpoint adds no production arithmetic, model tolerance, new backend
capability or qualification authority. Historical E1/C30d counters, public
boolean IQ2 APIs, CPU KV and the normal Metal speculation refusal remain
unchanged. The fixture runner explicitly sets `Q36_E1_ACCOUNTING=1` for
the controls below; opt-out overhead uses `0`. Full target, service and
device-loss runs were not executed.

**1. Enablement, storage and measured cost.** The prior static 128-entry
TLS array was `2,383,872` bytes per Metal Qwen thread on this arm64 ABI,
even when unused. `sizeof(e1_iq2_op_v2)` is now `18,624` bytes and an
entry `18,640`; the 128-entry pool is `2,385,920` bytes. A TLS pointer
is NULL until the *first enabled operation*; `Q36_E1_ACCOUNTING` is
cached once for the serialized forward owner's process lifetime. With
accounting off, begin, observe, CPU settlement and acceptance only take
the cached branch, allocate **zero** pool bytes and do not update v2
totals; the legacy ledger still runs as before. With accounting on,
`calloc` reserves one 2.276 MiB bounded pool per participating thread;
reusing an entry clears only the 184-byte scalar prefix and two trailing
flags, not the 256-command/256-slice arrays. The longest theoretical
acceptance search is 128 entries × 256 slices (plus a bounded slice
disposition scan); a missing consumer is reported as pending, not silently
counted as consumed. Capacity failure marks observer-invalid and does
not change the inference result.

The bounded CPU-only observer microbenchmark (`2,000` operations ×
`7` rounds per case, medians; synthetic success observation, **no
engine/Metal init or model**) is in
`/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-v2-overhead-off-20261204-v3/`
and sibling `iq2-v2-overhead-on-20261204-v3/`. Both monitored results
were valid, exit 0, no stop/cleanup signal. Off: pool `0`, first
begin/settle `41 ns`, direct-CPU branch `2 ns/op`, synthetic
publish/accept branch `4 ns/op`. On: pool `2,385,920`, first
begin/settle `21,708 ns`, direct-CPU record `72 ns/op`, synthetic
publish/accept record `95 ns/op`; accepting the last of 128 *one-slice*
pending records took median `375 ns`. Off's one-shot tail was below
the timer's reported resolution and printed `0`; **not** a zero-cost
claim. These are microbenchmark observations with short-loop,
compiler/thermal and clock uncertainty, not latency budgets or
model-level overhead. The pathological 128×256 search was not timed.

**2. Boundary and failure audit.** Entry is captured at the individual
`matmul_d`, gate/up pair, gathered multi or native down helper before
the backend attempt. A backend observation is folded only after its
actual commit/wait/copy path returns; the private result retains
submission, observed terminal, effective injected terminal, refusal
and publication separately. `matmul_d` accepts after scale/handoff;
decode gate/up accepts both slices at activation, grouped/prefill accepts
each chunk's gate/up slice before activation, and the optional native IQ2
down now accepts its own `Y[k]` slice in the expert-ordered routed
accumulation before scale/read. This down success boundary was missing
at `1047d823`; target down inventory is not IQ2, so the new test is
an isolated eligible **synthetic** path, not D5 authorization.
Whole-operation CPU fallback discards only actually published slices
and confirms CPU work after the CPU helper succeeds; no failed
command's output becomes published. The no-backend CPU path now
reports `CPU_DIRECT` separately from `CPU_RECOMPUTED` after any
observed backend attempt. Prior helper-return counters retain their
historical meanings.

The non-current finalization and acceptance error paths now invalidate
the **record passed to them**, not whichever later operation happens to
be active. Repeating a consumed slice while the same operation still has
other pending slices is observer-invalid, without disrupting the newer
active operation. Missing consumer evidence remains a live pending record,
with `pending_published` and `pending_consumer_unknown` dots in the v2
report; a phase/report snapshot cannot claim that work as selected GPU.
This is not a complete terminal outcome for a permanently abandoned
operation: cancellation/orphan finalization is still a closeout gap,
not an inference failure. Observer allocation/capacity/contradiction
and cumulative overflow mark v2 `invalid` and suppress that
operation's v2 totals without aborting production computation; a
failed CPU inference still does not call `cpu_done` and remains an
inference failure. The validator rejects duplicate acceptance and
output overlap, and now reconciles **each published command's own
slice units** to its covered units, even for incomplete evidence;
equal aggregate dots cannot hide reassignment to the wrong command.
Unobserved submission, terminal, publication and consumer remain
separate unknowns, not zero-valued successful bins. Cumulative totals
preflight every destination under the small v2 totals lock before
publishing any; a synthetic `UINT64_MAX` counter confirms no partial
wrap. No lock is held across inference, Metal completion or CPU copies.

| Reused or changed control | Objective result |
|---|---|
| `/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-closeout-terminal-20261204-v5/` | **PASS**, monitored, exit 0: historical four terminal lines unchanged; injected `Completed→effective Error` remains clearly simulated. Additional tests: command-specific slice reassignment and duplicate acceptance rejected (including a live partially consumed operation), unknown status/publication retained, synthetic native down not selected before routed accumulation, non-current finalization/acceptance errors preserve the newer active record, cumulative overflow fails observer-only, successful typed GEMV/GEMM/multi remain byte/boolean-compatible. A pre-consumption snapshot explicitly reports `pending=1 pending_published=2 pending_consumer_unknown=2`; after acceptance the entry finalizes. |
| `/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-closeout-pre-submit-20261204-v1/` | **PASS**, monitored: second GEMV and later chunk pre-submit refusals show no failed command submission, prior published slices discarded, CPU outputs byte-match. |
| `/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-closeout-dense-refusal-20261204-v1/` | **PASS**, monitored: registered owner remains held through CPU fallback and free; no false submitted/completed work. |

All five final control runs above (three terminal/refusal and two overhead)
met fixture admission (free `76–77%`, swap `1205.12 MiB`), minimum
sampled free `77%`, swap peak `1205.125 MiB`, zero sampled swap
growth, no monitor stop, signal or surviving child. These bounds
exclude full-model causal or device-fault claims.

**3. Metadata read/write/reset audit (no backend redesign).** The
count/byte pair is accessed only through `tensor_meta_add/remove/snapshot/
reset` under `g_tensor_meta_mtx`. Writers cover generic QT handle
publication, affine handle publication, copied IQ2 GEMV/GEMM
publication, whole-slot registration, tensor/slot destruction and
shutdown reset; a generation stamp prevents old-handle subtraction
after reinit. The paired `coli_metal_stats` reader takes that one lock
and never queries a device on closed admission. Count/byte units remain
QT weight-only, affine full resident charge, slot full length.
Attention count/latency writes and both getters use the attention
mutex; timestamps are captured before acquisition and there is no
unsynchronized attention reset. MoE count/timing readers and writers
retain `g_moe_stats_mtx`; residency flush read/add uses
`g_resset_mtx`, while availability writes happen under lifecycle
init/shutdown and the getter holds a live call admission. Registration
holds lifecycle before adding residency; unregister joins the
shutdown retirement before teardown resets the flag. No metadata
lock spans encode, wait, copy, slab owner drain or another stats
domain. The terminal fixture's 32-round paired snapshot and
shutdown/reopen stale-generation control pass; existing lease
retirement and independent registration prove progress in their
demonstrated interleaving. Raw `tensor_bytes`/handle ownership and
orphaned async terminals still have the separate contracts in B
above. No concurrent model destruction or actual GPU loss was tested.

**4. Minimum real synthetic dispatch control required for profile
sign-off (identified, not yet demonstrated):** build one *isolated*
Qwen CLI/serve-equivalent synthetic harness with the **same** linked
Qwen source, compile options, backend object and optional qpack
objects as the intended observation binary. Bind `sha256` of those
objects, linked binary, source inputs, SDK/device and a fresh,
non-inherited effective environment; no GGUF target or service.
Run one fixed S=1 and one S>1 routed synthetic gate/up step on
registered slabs (plus dense IQ2 and an ineligible-format CPU
fallback). Observe real mapped registration/owner holds, committed
commands, `Completed`, publication, activation consumption, CPU KV
authoritativeness and complete D1–D4 guards; count exact entry
calls to optional affine/qpack, fused layer GU, generic sync/async
MoE, fused attention, GPU KV, GPU down, spinner/residency,
untracked hazards and alternate tiers. Require zero excluded
dispatch **and** a positive retained path. A negative control must
reject each injected forbidden configuration *before* engine launch;
do not call an excluded unsafe shader to prove exclusion. Reuse
`c/tools/c30e_e1_observation_profile.py --check-only --spec ...`
for manifest refusal, and the existing monitored real-Metal
terminal/pre-submit fixture as a lease/outcome component. Neither a
self-asserted manifest, a different fixture link nor an unobserved
zero counter authenticates the desired runtime. A bound launch
record and independently verified call graph are still needed.

**5. Executable E1 closeout checklist (do not execute target arms
without fresh authorization).**

1. **Done, bounded:** verify each private `result.json` `valid=true`,
   source/build/input hashes, declared terminal lines, no cleanup
   signals and monitoring thresholds; replay pure
   `python3 c/tests/c30e_e1_observation_profile_test.py`.
   For changed code only, set `OUT` to a **new** directory outside
   the checkout and run, for example,
   `python3 c/tools/c30e_e1_terminal_fixture.py --fixture terminal --out "$OUT"`;
   select `pre-submit`, `dense-refusal` or `overhead` instead of
   `terminal` for the corresponding independent fixture.
   Overhead's two fresh process arms require `--accounting 0` and
   `--accounting 1` respectively. The runner enforces free≥40%,
   swap≤3400 MiB admission, free<20% / swap growth>256 MiB / 30 s
   stops and owned-process cleanup.
2. **Done, bounded:** implement/bind the single synthetic same-link
   dispatch control just described, including the zero-count
   exclusions, positive D1–D4 routes and disjoint/overlapping/CPU
   scratch intervals. Deny a changed executable,
   snapshot/layout, environment, failed registration or missing
   consumer; preserve all retained shared infrastructure.
3. **Decision needed:** explicitly defer optional *layer-wide* GU
   fusion while keeping gathered D3 multi, qpack/affine dispatch
   while keeping linked/init and metadata obligations, generic
   asynchronous MoE while keeping shared admission and retirement,
   and **dynamic CPU/Metal alternation** while qualifying approved
   pinned arms. If original D3 is interpreted to require layer-wide
   fusion, its exclusion is a **scope revision**, not a passed D3
   row. No optional exclusion waives a reachable shared defect.
4. **Incomplete, not blocked by missing C30d closeout:** independent review of the original D1–D4
   inventory/format guards, C30d 19-region/privacy and cleanup
   compatibility, real terminal error/device-loss limitation,
   no-orphan ownership and profile authority. Record each
   pass/fail/incomplete bin with source, negative control and bound
   artifact; do not convert an incomplete observation to zero.
5. **Blocked on approval:** choose strict or justified nonzero
   *model* policy (separate integer/f32 kernel limits, pinned
   reproducibility, cross-backend equivalence and exact speculative
   transaction). The existing strict cross-backend top-choice
   discrepancy `2/30` is **negative evidence**, not a new tolerance.
   After a fresh reviewed target authorization only, use the
   pre-registered finite numerical procedure in D above under
   free≥40%, swap≤2600 MiB admission, free<20% /
   swap>2900 MiB / 120 s stop and abort remaining arms.
   No dynamic alternation, normal Metal verify enablement or target
   run is authorized by this checklist.

**Disposition requested:** approve or revise the V2 opt-in/overhead,
down and consumer boundaries, command/slice/cumulative invariants,
metadata audit, concrete same-link dispatch control and each named
deferral/scope interpretation. Obtain numerical/reference approval
and independent qualification separately. **E1 remains unqualified;
no E2, C31 or Hy4 implementation.**

**Final scope disposition.** Optional layer-wide gate/up fusion is
deferred: the demonstrated D3 is gathered multi-dispatch, not layer-wide
fusion. If "original D3" was intended to require layer-wide fusion, that
intent requires explicit scope revision. qpack/affine dispatch is deferred
and not entered, despite linked objects; linked/init/metadata obligations
and qpack-symbol reachability remain. Generic asynchronous MoE is deferred;
its shared admission, retirement, owner and completion obligations remain.
Dynamic CPU/Metal alternation is deferred; only approved pinned CPU and
Metal-requested/actual-completion arms may be qualified. D1–D4,
C30d 19-region compatibility, shared metadata/lease/drain and all reachable
registrations remain applicable. No scope disposition waives a reachable
shared defect.

#### E1 same-link synthetic profile control

**Scope and artifact.** The new `c/tests/test_qwen36_iq2_profile.c` includes
the actual `qwen36.c` dispatch implementation and links the stock
`backend_metal.mm`, `qwen36_qpack.c` and `qpack.c` objects with
`COLI_METAL`, `QWEN36_QPACK`, OpenMP and the same framework libraries as
the ordinary Metal Qwen build. Test-only backend lifetime hooks are enabled;
the original Qwen `main` is renamed, so this is a **same-link isolated
harness, not the exact CLI binary or a service process**. There is no
model/snapshot read, generation or target authorization. The monitored
`--fixture profile` runner starts a fresh process with a fixed, non-inherited
effective environment; the child asserts the IQ2/batch/accounting toggles,
qpack container absence and disabled fusion, resource-set, untracked,
expert-int8, lookup and MTP toggles. The runner records the exact build/link
commands, 65 source/dependency hashes, four object/binary hashes,
runtime libraries and full `nm` linked-symbol inventory; the binary retains
`coli_qpack_open`, affine, IQ2 GEMV and multi symbols (no dead stripping).
See the immutable private
`/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-profile-synthetic-20261204-v12/`
`result.json`, `fixture.log`, `memory.jsonl`, `linked-symbols.txt` and
`source.patch`. `valid=true`, exit 0, free admission 76%, minimum sampled
77%, swap admission 1197.12 MiB / peak 1197.125 MiB, no stop, cleanup
signal or surviving child. Prior failed **synthetic** v1–v6 attempts
remain outside Git and have no qualification status; passing v7–v11
preceded the final harness revision and are not the bound result.
The v12 artifact remains the same-link baseline; it was not rebuilt by
the post-v12 actual-slice rerun. Fresh bounded reruns of the changed
source were `/tmp/c30e-closeout-profile-v4/` and sibling
`/tmp/c30e-closeout-terminal-v1/`,
`/tmp/c30e-closeout-pre-submit-v1/` and
`/tmp/c30e-closeout-dense-v1/`. These are diagnostic closeout evidence,
not replacement qualification artifacts.

**Observed path matrix (synthetic 256→32 gate/up, Q4_0 CPU down, one
preloaded mapped expert slot; no target tensor inventory claim):**

| Control | Actual observation and limit |
|---|---|
| D1 mapped owner and metadata | Three 16 KiB aligned host ranges registered; all three exact backend owner hold/release checks succeeded, overlap was rejected, and all ranges unregistered after the dispatches. Since no GGUF loader runs, the Qwen zero-copy policy gate and its interval/byte telemetry are set in the harness **only after these actual backend registrations**, not authenticated by `gguf_zc_init`. Raw registered slabs do **not** charge `coli_metal_stats` tensor count/bytes (`0/0` before and after); the prior metadata domain includes *counted tensor/slot handles*, not arbitrary slab registration. Real command lease/drain interleavings and shutdown/reinit generation are reused from the accepted terminal/ownership controls at the focused checkpoint. A mapped target GGUF and its 78 real intervals are historical evidence, not re-created here. |
| S=1 D2/D4 | Actual `moe_gq_run→moe_gq_decode→try2_batch→try2_act→GEMV` path: two real completed/published commands, 64 output dots accepted at activation, no CPU fallback, CPU Q4_0 down, owner holds released. Optional layer-wide fusion was effectively off. |
| S=2 D2/D3 | Actual gathered `moe_gq_run→try2_batch→multi` path: one completed/published command, both 2×32 gate/up slices accepted before activation (128 dots), no CPU fallback. This is **gathered D3**, not layer-wide fusion or target prefill/verify. |
| D4 uncovered/format | Unregister up only: gate physically submitted/completed/published (32 dots), up **pre-submit** refused due to no matching registered interval, then CPU completed both matrices and discarded the first published slice (32 dots). V2 `CPU_RECOMPUTED=64` here describes whole-operation CPU recomputation after an attempted pair, **not** proof that the refused second command or every output dot was physically computed twice on GPU. The approved pre-submit pair/chunk and post-submit injected-error controls distinguish those other boundaries. Mixed Q4_0 up remained on CPU with **no IQ2 command**. Batch-off, 65/128 refusal, partial multi resolve, copied/registered overlap and registration unwind are reused from the earlier accepted fixture matrix; this harness does not re-execute them. |
| CPU state and exclusions | CPU f16 KV put/dot round-trip and standalone GPU KV-write refusal were executed. No full DeltaNet or speculative transaction was run. `QWEN36_QPACK` was absent while qpack/affine **symbols were linked**; no qpack container opened by the synthetic entry path. The source-rooted Qwen path and exact environment exclude the optional layer-wide GU, alternate tiers, generic/async MoE, fused GLM, GPU down (Q4_0), spinner and untracked/residency variants in this run; **not** an independent all-entry-point dispatch counter or proof about a different executable. Stock backend init, registration, normal resource and retirement dependencies remain linked and relevant. |

**Interrupted and reused scratch.** A live V2 published record
abandoned before its consumer remains pending/unresolved. Before opening a
new output interval, `q36_e1_v2_begin` now invalidates any live, older
published slice overlapping that interval; the old command cannot
misattribute a later consumer at the same or partially overlapping
scratch address. The synthetic control abandons a two-dot slice, reuses
its second address for a new CPU operation, checks one observer-invalid
record, no stale consumed GPU dots, unchanged scratch values and
successful new CPU completion. A distinct abandoned slice remains
explicitly pending at report time and is then invalidated by a
test-only interrupted-owner action. This is observer bookkeeping,
not a production cancellation hook or a claim that every orphan
terminal is finalized. Capacity/overflow failure remains observer-only;
inference returns remain unchanged. Concurrent owner destruction and
actual device loss are not covered.

**Actual slice closeout.** The prospective interval is no longer inferred
only from the first pointer and total units. A small `begin_slices`
boundary accepts actual gate/up and gathered output pointers and each
slice's unit count; it is used for pair/gathered dispatch and for
CPU-only owner settlement. The bounded profile now separately proves a
disjoint two-slice operation, an overlap with reused scratch, and a
CPU-only two-slice direct completion. These controls cover
non-contiguous gate/up and multi-matrix buffers. The prospective interval
array is sized as two endpoints per `E1_V2_MAX_SLICES` entry and validates
against that same bound; bounded controls exercise 128, 129, 256 and rejected
257-slice cases. CPU scratch reuse is checked before writes as well as at
dispatch admission: this includes the actual interleaved gate/up output
slices in mixed-format decode, contiguous gathered and down buffers, and
early CPU fallback/refusal paths. The current operation is retained while an
older overlapping abandoned record is invalidated. These observer controls
do not create a general ownership framework or claim concurrent owner
destruction.

**Configuration versus execution.** The offline profile validator's
12 build/launch and 6 effective negative controls were already accepted:
it refuses injected forbidden configurations **without starting the
engine**. It does not authenticate actual runtime selection. The v9
positive evidence is separately bound to its built executable, linked
objects, fresh environment, live registration, real command completion,
publication and Qwen consumer accounting. Its absence-of-excluded-path
argument is *source reachability plus fixed configuration and observed
positive routes*, not a universal zero-dispatch proof. A target CLI/serve
must still bind the same artifact, effective profile and all excluded
entry points independently; a manifest alone cannot do that.

**Changed-source regression and overhead.** The overlap guard changed only
V2 observer admission, not inference. Existing monitored terminal,
pre-submit and dense-refusal controls were repeated after the overlap
change (before a further huge-unit fail-closed guard) at sibling private paths
`iq2-profile-closeout-terminal-20261204-v1/`,
`iq2-profile-closeout-pre-submit-20261204-v1/` and
`iq2-profile-closeout-dense-refusal-20261204-v1/`: all `valid=true`,
exit 0 and retain the same declared terminal/refusal outputs. The final
small integer-overflow guard was compiled and exercised through v10's
ordinary bounded inputs; its huge-unit rejection is source-checked,
not an independent huge-unit fixture. A separate pair of monitored
same-source overhead runs in
`iq2-profile-overhead-off-20261204-v2/` and
`iq2-profile-overhead-on-20261204-v2/` measured off: `0` pool bytes,
`2` ns/direct CPU operation and `4` ns/publish-accept operation;
on: `2,385,920` pool bytes, `64` and `199` ns/op, with `500` ns
median last-of-128 acceptance. First-operation values were `208` ns
off and `13,000` ns on. These noisy short-loop medians differ from
the earlier accepted V2 baseline; the reused-scratch scan is included,
but they are **not** model latency budgets or pathological 128×256
slice-search measurements.

**Retained obligations and independent decisions.** D1 capacity/lease
guards, D2 chunk and D3 gathered batching, D4 per-matrix refusal and
CPU fallback have the cited bounded and historical controls; additional
real-file shape/format and target effective-launch coverage remain open.
The shared metadata lock/generation and owner drain have independent
accepted bounded fixtures; this run confirms the raw-slab accounting
distinction, not a blanket concurrent shutdown proof. C30d r2's
19-region frozen history and privacy-preserving artifact separation
remain unchanged. The existing r2 runtime validator was also run against its
retained six-request ON timing records: the gate's 57 checks are 42 offline
plus 15 runtime assertions, including actual phase/call reconciliation and
nested-envelope no-double-counting controls. The E1 test adds a bounded
schema/value privacy control and exercises those 15 runtime assertions and
the existing C30d accounting on the retained ON/OFF records; this is not
production privacy qualification or a substitute for independent target
validation. Private storage alone is not a filtering test. A real device
`Error`, full logits, live KV/DeltaNet state, speculative interior depths
and independent final qualification are likewise outstanding.

Approval is still required for the separately proposed optional
*layer-wide* GU fusion exclusion (if original D3 requires it, revise
scope explicitly), qpack/affine dispatch exclusion despite linked
objects, generic async MoE and dynamic backend alternation deferrals.
Keep D1–D4 and all reachable shared infrastructure. Choose strict
model-level compatibility or justify **pre-approved** nonzero logit,
state and continuation budgets before any new target run. Preserve
the integer reference `max_norm≤1e-5`, f32 `≤0.01`, batch-one exactness
and the sole approved 256×1 exception; none is a model-level
tolerance. Existing 2/30 cross-backend top-choice discrepancies reject
an unqualified strict equivalence claim. No heterogeneous alternation
is authorized. **E1 remains unqualified; no E2, C31 or Hy4 work.**

**Consolidated final qualification execution plan.** The C30d workload is a
replayable workload component, not a replacement for the previously proposed
E1 qualification matrix. All items below require fresh authorization for
target execution and independent validation. No target execution is
authorized by this plan.

1. **Pre-register workload, prefixes and context.** Bind the exact frozen
   target snapshot and layout. Reuse
   `researchLogs/logs/colibri-c12-workloads/c30d_workload.py` as one workload
   slice (one 8-token warm-up probe, three 192-token pattern requests and two
   96-token natural requests, with fresh prompt-cache/session nonce state), but
   also pre-register two independently selected fixed prefixes: one
   clear-margin and one near-boundary case. For each, record a cold checkpoint
   and a matched logical-reuse checkpoint, plus the proposed upper-context
   checkpoint and explicit prompt/context lengths. Cover those inputs across
   the applicable prompt-prefill and ordinary-decode obligations; do not infer
   upper-context or reuse coverage from the C30d requests alone.
2. **Ordinary CPU and Metal execution.** Run matched ordinary arms with the
   normal Metal speculation safety gate intact and no force/diagnostic hooks.
   Establish actual target IQ2 gate/up registration, dispatch, completion,
   publication and consumption, and accurately classify every CPU fallback
   and refusal. Ordinary Metal execution must not be used to authorize
   speculative Metal execution. Preserve the target 40-layer/256-expert/
   top-8 IQ2 and CPU-down layout; synthetic model or registration-only results
   do not satisfy target-path evidence.
3. **Controlled verification is separate.** Treat speculative verification,
   acceptance, rejection and rollback as a separate arm requiring its own
   explicit authorization and reviewed harness/procedure. Do not remove,
   bypass or override the normal speculation safety gate to obtain this
   evidence. If separately authorized, cover the previously proposed
   no-draft, all-accepted, zero-accepted and every interior retained depth,
   repeated reject/accept and following ordinary continuation. Preserve
   cold/reuse checkpoints, both prefix-margin classes and declared context
   coverage where applicable. Normal-gate refusal evidence is not controlled
   Metal-verification evidence.
4. **State, numerical and transaction decisions remain open.** Bind binary,
   source/object, snapshot/GGUF, configuration, model identity, request/prompt
   hashes and sampling state. Compare full logits, routing decisions, live
   KV and DeltaNet recurrence/conv state at matched semantic checkpoints
   across prefill, ordinary decode, any separately authorized verify path and
   continuation. Verify exact transaction metadata, committed prefix,
   accepted-token ordering, no rejected-state reachability, and restoration.
   Record C30d 19-region phase sums and no-double-count relations on actual
   target records. The existing integer-reference `max_norm≤1e-5`, f32
   `≤0.01`, batch-one exactness and sole 256×1 exception are operation-level
   controls, not model-level acceptance decisions. Preserve the observed 2/30
   strict cross-backend top-choice discrepancy as negative evidence. Full
   numerical/state limits and pass decisions remain outstanding; do not
   invent or change tolerances.
5. **Resource gates and aborts.** Admission: free≥40%, swap≤2600 MiB and no
   stale target fixture/service process. Stop on free<20%, absolute swap usage
   >2900 MiB (not swap growth), or runtime >120 s. Abort remaining arms and
   preserve partial evidence for device `Error`, queue loss, trace drops
   above the agreed completeness threshold, correctness mismatch, restore
   failure or process instability. Never run more than one large model
   instance or dynamic alternation.
6. **Private evidence and hashes.** Preserve final diagnostic evidence in
   the established private evidence root outside temporary directories.
   Archive paired outputs and prompt/output hashes, exact effective
   environment and logs, snapshot identity, binary/source/object hashes,
   linked symbols/call graph, registration intervals, dispatch/terminal/
   publication/consume observations, KV/DeltaNet/rollback snapshots, C30d
   ledger, resource samples, cleanup/restoration proof and an independently
   checked source/evidence index. Reconcile each final candidate against
   the retained v12 evidence by hashes and declared differences; never
   overwrite v12 or treat a replacement as historical evidence. Keep
   synthetic same-link and CPU KV artifacts labeled diagnostic.
7. **Independent validation.** An independent reviewer must replay the
   frozen evidence, verify effective-path identity rather than manifest-only
   configuration, apply a schema-specific privacy review to retained
   values, recompute C30d phase/envelope relations, inspect every target
   output/state snapshot, confirm no fallback or excluded path was counted
   as completion, and record pass/fail/incomplete against D1-D4 and the
   still-open numerical/state/transaction criteria. Review approval and
   clean restore are required before E1 can be called qualified.

Until that finite target arm passes, retain `E1 remains unqualified`.

#### Focused correction closeout (2026-12-04; bounded controls only)

The corrected same-link synthetic profile is retained at
`/Users/creemac/colibri/c30e-e1-evidence/safety/iq2-profile-corrections-20261204-v17/`.
It passed with `valid=true`, including 128, 129, maximum 256 and rejected 257
slice counts, interleaved gate/up scratch reuse, abandoned-result invalidation,
and active CPU fallback preservation. It loaded no target model and started no
service. SHA-256: `source.patch`
`4d5726301532639d9d066214ec615120100355856241cc5470e7fade7ad3847e`,
`c30e-iq2-profile`
`d1bcc7393a952e392ce7fdce003de4d45cf3dfba453ee494488ab5b8781d21d4`, and
`result.json` `efcca408dc4ed8124ab3dc1a6ea81785b87aa5884146c2be74dcd4e3dd800f84`.
The persisted bounded C30d/privacy control log is
`closeout/closeout.log` (SHA-256
`81ce68410cc2e5c9be4e2c136ddf1bb7618c1dde0c27dfecc68564a527d48036`):
six retained r2 rows passed 15 existing runtime checks and actual prompt
envelope residual reconciliation with verify kept separate. Schema controls
are test-local; production privacy remains unqualified.

The v12 historical anchors remain unchanged: `result.json`
`f3f65499087f87dee28db2fd0c002a054ea5ba488f662a7d7b0076fce4340a70` and
`source.patch`
`c333fe2c98adf4f602083b6ba487f4efe73da993acf647260ee64166c86dadc8`.
The non-Metal source syntax check passed. No target execution, new capability,
tolerance change or speculation-gate removal occurred. E1 remains unqualified;
no E2, C31 or Hy4 implementation began.

### Phase E2 — unified observer implementation and deterministic checks

- Add trace interfaces behind a disabled-by-default build/runtime gate, bounded
  buffers, schema validator, conversion to Perfetto/Chrome trace JSON, and a
  human-readable worker/task ledger.
- Fixtures cover: CPU-only, one OMP barrier, known dependency chain, independent
  ready pair, S==1 eligible Metal call, supported and unsupported S>1 shapes
  according to the post-development capability matrix, backend init
  failure, explicit CPU fallback, ring overflow, missing clock pair, invalid
  counter, and parent/child no-double-counting.
- Validate stable IDs, no prompt leakage, event order, drop accounting, exact
  C30d envelope relations, and no observer state mutation when disabled.
- Include Qwen logical KV work even when no Metal call site is reached:
  correlate operation, phase, shape/row count, layout/semantics eligibility,
  actual API invocation, CPU execution and reason (direct CPU path, disabled
  capability, incompatible semantics/shape, attempted fallback, or unknown).
  Qualify this distinction with E3 diagnostics; never probe a disabled shader.
- Stop for review before running any executable or service.

### Phase E3 — future authorized observer qualification and minimal smoke

- Isolated side binary/state only; preserve and verify original process/binary,
  configs and observer before/after. Never run two large model instances on the
  16 GB machine.
- A CPU smoke and a Metal-requested smoke must prove: binary identity, requested
  setting, backend initialization, eligibility decision, dispatch ID, command
  commit/completion, valid GPU time where supported, output correctness hash or
  explicitly approved numerical tolerance, and observed fallback reason.
- No silent CPU fallback can count as a Metal result. Any numerical-tolerance
  contract change needs explicit user approval first.
- For each newly supported prefill, decode and verification path, separately
  prove GPU dispatch/completion and numerical and model-state correctness,
  including speculative rollback where applicable.

### Phase E4 — first formal execution footage and Qwen KV relevance decision

- Archive qualified observer and workload identities with each formal capture.
  Use the logical KV events to distinguish actual calls from equivalent CPU
  work with a demonstrably compatible layout, transform and dependency order.
  Report frequency, duration, coverage and gaps across phases. CPU cache writes
  alone do not imply semantic equivalence; absent GPU dispatch does not imply
  irrelevance. State actual relevance, demonstrable potential, or relevance
  not established, with evidence and uncertainty.

- Interleave repeated CPU-only and Metal-enabled arms; hold model, workload,
  context/reuse state, thermal preparation, memory budget and configuration
  fixed except for the measured factor. Randomize/interleave arm order and
  quantify variability.
- Separate cold prefill, live reuse, ordinary decode, and speculative verify;
  replay identically where possible, otherwise label divergence and do not make
  paired causal claims.
- Use routine contexts 2K/8K/16K/32K/45K within memory and correctness limits;
  32K is the primary long-context investigation and 45K the practical upper
  validation ceiling. Go larger only for a specific unresolved question. Use
  selective intensive windows in growing sessions and prefix caching/state
  restoration where appropriate; distinguish cached from cold prefill and avoid
  unnecessary expensive repeats. Extrapolation must identify uncertainty and
  possible nonlinear paging, pressure, contention and thermal effects.
- Proposed abort triggers for review: memory-pressure/compression/swap evidence;
  thermal/power state that prevents comparability; trace drops above the agreed
  completeness threshold; correctness mismatch; GPU error; persistent queue
  delay with no valid calibration; or service restoration uncertainty.

### Phase E4.5 — conditional standalone GPU KV repair and matched replay

If E4 establishes actual or demonstrable potential relevance, retain the
pre-repair footage and repair under the qualified CCTV observer. Independently
qualify shader bindings, row bounds and offsets, aligned and copied host
visibility, refusal/fallback, lifetime, numerical and model-state parity and
rollback. Development and qualification captures are diagnostic. Only after
independent qualification and review, repeat the affected E4 workloads with
matched inputs, state, configuration and tracing; compare formal pre/post
footage for correctness, dispatch, CPU fallback and cost.

### Phase E5 — future real-agent validation, footage analysis and assessment

Run only approved Brewer tool-driven workloads that grow context and exercise
real serving responsiveness. Preserve privacy filtering; compare representative
session classes rather than six short synthetic probes. Compare uncontended
Colibri/Brewer against concurrent Bionic/Gemma assistance using the finest reliable
system-level observations, without modifying Bionic. Measure available shared CPU
and GPU use, bandwidth contention, unified-memory capacity/residency/pressure,
thermal/power effects, worker availability, latency and throughput; distinguish
direct measurements from proxies and unknowns. Report cold/reuse,
ordinary/speculative, contention, overhead, and confidence separately. End with
a ranked expert recommendation, explicit benefit bounds, costs/risks, and the
single smallest C31 experiment—not an automatic scheduler implementation.

### Phase E6 — continuing deferral if KV relevance was not established

Retain row 22, the defect record, observed coverage and remaining unknowns.
Do not require speculative repair for C31; the E5 evidence review and C31
approval gates still apply. Reopen if new workload evidence establishes relevance.

## 8. Required outputs

1. Capability/source matrix: supported, inferred, unavailable; source symbol
   and SDK/device evidence; every fallback reason.
2. Combined visualizable timeline (Perfetto/Chrome trace JSON or appropriate
   native Instruments export), plus plain event ledger; nested CPU task and GPU
   queue/command/dispatch ranges with calibration validity.
3. Per request/phase/task/worker distributions: work units, elapsed/scheduled
   time, waits, rates, barriers, dependencies, drops and unknown time.
4. CPU/GPU overlap/dependency explanation, resource/counter report, memory and
   thermal/pressure limitations, and coverage/gap matrix.
5. Comparative workload report with variability, observer overhead, correctness
   result, restore evidence, negative outcomes and external validity limits.
6. Expert assessment: bottleneck/critical path; ready tasks; conservative
   recoverable lower/upper bounds; where GPU helps, does not help, or remains
   unknown; prioritized C31 candidates with expected bounds and risks.

## 9. Acceptance criteria for C30e research completion

C30e is complete only when, for each approved representative workload:

- the trace identifies its evidence/provenance, phase and task graph coverage;
- it explains the critical path and all material ready/non-running time, or
  labels the residual unknown with a reason and bound;
- it provides conservative recoverable-time bounds rather than a capacity-body
  estimate;
- it positively identifies actual GPU execution for claimed GPU results, or
  documents a defensible unsupported/fallback/negative finding;
- each newly supported prefill, decode and verification path separately has
  positive GPU execution evidence and numerical and model-state correctness,
  including speculative rollback where applicable;
- it reports supported counters and limitations without claiming GPU-thread or
  core residency absent evidence;
- it passes correctness, privacy, overhead, trace-completeness and restoration
  gates; missing required evidence fails closed;
- it gives prioritized, actionable C31 recommendations and decision gates—or
  explicitly recommends no C31 placement change.

The expert assessment must cover individual worker capabilities, assignment
quantity/complexity and efficiency, CPU/GPU workload suitability, critical-path
bottlenecks, recoverable capacity, contention and causes, and opportunities for
demand-driven dependency-aware allocation. Rank proposed architectural changes
with evidence, anticipated benefit bounds, risks and the smallest meaningful C31
experiments. Capability development and observer qualification alone do not
complete C30e: collected execution footage must be analyzed.

An observer that merely starts, emits JSON, or shows CPU utilization does **not**
meet this specification.

## 10. Source reading list for Terra

- `docs/experiments/C30E_E0_CAPABILITY_MATRIX_AND_IMPLEMENTATION_MAP.md` —
  supporting static inventory; start with §0, §1.4 and §9.1. Its proposed
  decisions do not override this master.
- `docs/experiments/C30C_TASK_DEPENDENCY_MAP.md` — source-backed dependency
  history and speculation corrections.
- `docs/experiments/C30D_INDEPENDENT_TASK_CATALOGUE.md` and
  `C30D_TASK_CATALOGUE_SUMMARY.md` — 70-task legality/resource map.
- `docs/experiments/C30D_BASELINE_AND_QUALIFICATION.md` — C30d invariant and
  qualified r2 ledger.
- `docs/experiments/QWEN36_EXECUTION_ARCHITECTURE_AUDIT.md:191-252` — C30d
  hook ownership and what remains resource-specific.
- `docs/experiments/REAL_AGENT_SERVING_OBSERVER.md` and
  `c/tools/serve_observer.py` — existing passive observer boundary.
- `c/qwen36.c` (Metal setup, zero-copy registration/unregistration and caller
  cleanup), `c/backend_metal.h`, and `c/backend_metal.mm` (slab
  register/resolve/unregister/shutdown plus sync and async dispatch) — actual
  lifetime/dispatch surface; audit exact current line locations before editing.
- `c/tests/test_iq2_xxs_metal.c` — existing focused registration/GEMV test
  surface, insufficient by itself for the E1 lifetime gate.
- `docs/metal_implementation.md`, `docs/METAL-M5MAX-PERF-REPORT.md`, and
  `docs/METAL-M1ULTRA-FMT2-REPORT.md` — prior backend constraints, explicitly
  not predictions for M4 IQ2_XXS.
- `researchLogs/logs/c30d-runtime-r2-20261202/` — qualified r2 evidence;
  `researchLogs/logs/c30d-runtime-20261202/` — historical r1 only.

## 11. Authorization boundary

The user has explicitly authorized the backend-wide registration lifetime
contract and necessary isolated builds, deterministic tests and bounded E1
qualification experiments. Preserve the frozen binaries, production service,
configuration, and C30d evidence. E2 requires independent E1 qualification,
review and approval; C31 requires reviewed and approved C30e findings and
appropriate authorization. This authorization does not extend to production
service changes or a scheduler redesign.
