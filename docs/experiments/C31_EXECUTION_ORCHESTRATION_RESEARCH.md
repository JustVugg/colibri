# C31 — Execution orchestration research

**Status:** living research document; Phase 0 (understanding). No C31 milestone
is open.
**Created:** 2026-12-03
**Branch:** `feature-IQ2_XXS`
**Predecessor:** C30, qualified at commit `8ac2b3c5` (instrumentation,
qualification gate, workload); C30c/C30d documents committed at `7d544c11`.
**Current HEAD at creation:** `7d544c11`.

> **Working rule.** C31 exists to understand the execution possibilities before
> changing the architecture. Nothing in this document authorises a scheduling,
> worker-allocation, kernel, numerical or serving change. A change becomes
> legitimate only when a milestone is explicitly opened, its experiment is
> pre-registered against the acceptance criteria below, and its evidence is
> recorded here.

This is the authoritative record for C31 observations, decisions and
conclusions. The C30 documents remain authoritative for C30. Where this
document cites a C30 result, it references the source rather than restating its
tables.

---

## 0. How this document is maintained

- **Living, append-biased.** Add dated observations and decisions as they occur.
  Correct an earlier entry explicitly; do not silently rewrite history.
- **References, not duplication.** C30 evidence stays in the C30 files. This
  document records only what C31 inherits, what C31 asks, and what C31 learns.
- **Evidence labels.** Every material claim is `MEASURED`, `INFERRED`, or
  `HYPOTHESIS`. Measurements name their artifact. Source-based reasoning is
  `INFERRED` until measured.
- **No premature milestones.** `C31a`, `C31b`, … are assigned only when a
  question is ready for a bounded experiment. They are not a pre-planned
  roadmap.
- **One variable at a time.** Service-affecting experiments run one at a time,
  with the original service restored afterwards.

---

## 1. Starting point inherited from C30

C30's decisive result for C31 is not a speed-up. It is a trustworthy phase
ledger plus a dependency map detailed enough to ask where orchestration could
legally and profitably apply.

| Inherited asset | What C31 takes from it | Authority |
|---|---|---|
| C30d qualification | 19-region ledger; prompt-prefill, ordinary-decode and speculative-verify phases separated; SGEMM prefill attention booked without claiming Accelerate's pool; DeltaNet recurrence split by phase | `docs/experiments/C30D_BASELINE_AND_QUALIFICATION.md`, §3–§4.1; commit `8ac2b3c5` |
| C30d runtime evidence | Strict gate PASS (57 checks); 6/6 outputs identical; every row satisfies the 4x MoE/attention relation and the 30-layer DeltaNet relation | `researchLogs/logs/c30d-runtime-r2-20261202/` (r1 is historical at `researchLogs/logs/c30d-runtime-20261202/`) |
| C30c dependency map | Task-level inputs, outputs, shared state, prerequisite classes and completion boundaries; decode-width and verification facts; mmap residency behaviour | `docs/experiments/C30C_TASK_DEPENDENCY_MAP.md` |
| C30d task catalogue | 70 mathematically independent tasks currently executed sequentially, with the actual reason each is serialised and its earliest valid execution point | `docs/experiments/C30D_INDEPENDENT_TASK_CATALOGUE.md` |
| C30d catalogue summary | Functional categories, mandatory ordering, candidate overlap pairs and the independence still uncertain | `docs/experiments/C30D_TASK_CATALOGUE_SUMMARY.md`, §2–§6 |
| Execution architecture audit | Persistent artifacts and ownership; where work is parallel versus ordered; what telemetry can and cannot establish | `docs/experiments/QWEN36_EXECUTION_ARCHITECTURE_AUDIT.md` |
| Qualification workload and scripts | Deterministic six-request workload, strict gate and OFF/ON comparison harness | `researchLogs/logs/colibri-c12-workloads/c30d_workload.py`, `c30d_preflight.py`, `c30d_compare.py` |

**Precedence note.** The C30d paragraph in
`QWEN36_EXECUTION_ARCHITECTURE_AUDIT.md` §7 predates the r2 qualification and
still describes 16 regions and pending runtime activation. For C30d region and
qualification facts, `C30D_BASELINE_AND_QUALIFICATION.md` is authoritative.

### 1.1 Baseline configuration

The C30 baseline is the canonical IQ2_XXS `.colibri` container on the Apple M4
host: `c/qwen36`, `OMP_NUM_THREADS=6`, `--ctx 80000`, `Q36_MTP=0`, prompt cache
on, `COLI_TIMERS=1`, `KV_SLOTS=1`, `Q36_EXEC_PROFILE=1` for observation. The
running original binary has always been kept separate from the side
experimental binary. Configuration and restore evidence are recorded in
`C30D_BASELINE_AND_QUALIFICATION.md` §5 and the C30 capture directories.

### 1.2 What C30 leaves unresolved

These are inherited unknowns, not C31 conclusions:

- Decode-wall reconciliation remains uneven: in the r2 six-request run the
  instrumented decode regions covered 4.0% of pattern decode wall but 55.0% of
  natural decode wall.
- The MoE envelope is measured, but its interior (routing, hold/page-fault,
  gate/up, activation, down, ordered accumulation, coordination) is only partly
  separated.
- `pre_dn_conv` / `pre_dn_rec` on the batched prefill path, `decode_step_s`,
  `decode_expert_fetch_s` and `decode_compute_s` remain gaps.
- Per-thread body times are aggregated; worker imbalance and barrier time are
  not directly attributable.
- The C30 overhead A/B is a single sample per phase and was noisier than r1;
  it is not a confidence interval.
- Request-level concurrency is present in the codebase but off under
  `KV_SLOTS=1`; no safe-concurrency or demand measurement exists.

C30 deliberately made no scheduling recommendation. C31 starts there.

---

## 2. Scope

### 2.1 In scope

- Building a causal, per-request model of where wall time goes across prompt
  prefill, speculative verification and ordinary decode.
- Enumerating orchestration possibilities: legal overlap, deferral,
  reordering, resource sharing, worker/pool coordination, speculation
  scheduling, and request admission/concurrency.
- Measuring the **cost** of orchestration itself: fork/join, barriers,
  wake-ups, cache/TLB interference, memory bandwidth, page-cache pressure and
  expert-residency interference.
- Determining which possibilities are worth an architectural experiment, and
  which should be rejected or parked.
- Improving observability only where a specific C31 question requires it.

### 2.2 Out of scope unless a later question establishes otherwise

- Changing model mathematics, quantisation, kernels or accumulation order.
- Committing to threads, async tasks, continuous batching, GPU offload or any
  other implementation before the critical path and resource limits justify it.
- Treating the C30 six-request qualification workload as sufficient evidence
  for a production adoption decision.
- Modifying `canonical.sh`; it is a convenience launcher, not the authority for
  this experiment.
- Running architectural experiments against the live service without a
  supervised window and a restore plan.

---

## 3. Research objectives

**O1 — Reconcile the critical path.** Produce a per-request accounting that
connects gateway wall time to prompt, verify and ordinary-decode work, and
quantifies what remains unexplained in each phase.

**O2 — Explain the dominant regions causally.** Determine whether the large
MoE and verification envelopes are dominated by arithmetic, expert residency
and page faults, memory bandwidth, coordination/barriers, or serial glue.

**O3 — Map legal orchestration.** Turn the C30 independence catalogue into a
practical legality/resource matrix: which work may overlap, what it shares,
what ordering it must preserve, and what coordination it would require.

**O4 — Measure the cost of overlap.** Establish whether candidate overlaps
produce end-to-end wall reduction after accounting for contention, rather than
merely moving work between timers.

**O5 — Decide with evidence.** Accept, reject or park each candidate against
pre-registered criteria, and leave a reproducible record sufficient for a later
architectural decision.

---

## 4. Research questions

### A. Critical path and accounting

**Q1. What is the complete per-request wall decomposition?** How much of prompt
prefill, verification and ordinary decode is covered by the ledger, and where
is the residual? Does the residual differ by request kind, prompt length,
decode length and speculation behaviour?

*Why it matters:* an orchestration change that targets a region covering a
small fraction of wall time cannot produce a meaningful end-to-end result.
*Evidence needed:* reconciliation of C30 r2 rows plus additional request kinds;
no code change initially.

**Q2. Inside the MoE envelope, what actually dominates?** Separate routing,
expert hold/residency and page-fault behaviour, gate/up, activation, down,
ordered accumulation, and coordination. Is the split stable across prefill,
verify and decode?

*Why it matters:* "MoE is large" does not distinguish a compute problem, a
memory/residency problem, or a scheduling problem. Each implies a different
orchestration response.
*Evidence needed:* existing hold/subset timings, `Q36_MOE_PROF` diagnostics,
expert-level distributions, and page-cache/memory-pressure observations.

**Q3. Why does ordinary-decode coverage vary so much?** Is the pattern-request
decode wall mostly speculative verification plus inter-forward glue, while the
natural-request wall is more ordinary S==1 work? What are the forward-width and
verification-row distributions?

*Why it matters:* C30c established that verify time previously appeared only as
the gap to gateway decode wall. C30d now separates verify, so the old
explanation must be re-tested rather than assumed.
*Evidence needed:* per-request forward counts, verify widths, ledger residuals
and gateway/engine boundaries.

### B. Legal overlap and coordination

**Q4. Which C30 independent tasks are genuinely legal to overlap?** For each
candidate pair, what inputs must be ready, what shared buffer or state is
written, what ordering preserves bit-exactness, and what resource (OMP team,
Accelerate pool, expert slots, page cache, memory bandwidth) would be
contended?

*Why it matters:* C30's catalogue establishes mathematical independence, not
execution legality or profitability.
*Evidence needed:* the catalogue's dependency classes plus a C31 legality and
resource matrix.

**Q5. What does coordination cost?** For fork/join, barriers, wake-ups, task
dispatch and cache/TLB interference, what is the measured overhead relative to
the work being overlapped? At what granularity does overlap stop paying?

*Why it matters:* a 1 ms overlap of 50 µs of useful work is a regression even
if it is "parallel".
*Evidence needed:* microbenchmarks with matched serial controls, then
end-to-end confirmation.

**Q6. How do the OMP team and Accelerate's SGEMM pool interact?** During
prompt SGEMM attention, is the six-thread OMP team measurably idle? Can
independent trunk work use that capacity without oversubscribing the host or
disturbing the SGEMM path?

*Why it matters:* C30 records the SGEMM call boundary but deliberately does not
claim Accelerate's internal topology. Pool composition is an open orchestration
question, not an established opportunity.
*Evidence needed:* occupancy and overlap experiments with explicit worker
counts; no inference from thread count alone.

### C. Resources, topology and measurement

**Q7. How much do memory bandwidth, page cache, expert slots and mmap faults
bound orchestration?** Does overlapping increase fault stalls, eviction or
memory pressure enough to erase the gain?

*Why it matters:* expert "loading" is zero-copy mmap and faults land inside the
matmul. Overlap can turn a latency win into a memory-pressure loss.
*Evidence needed:* memory-pressure and page-cache deltas alongside timing;
expert-residency traces.

**Q8. How should worker topology and thermal state be handled?** Given macOS's
limited public thread/core observability, what experimental design prevents
core residency, frequency drift or thermal state from being mistaken for an
orchestration effect?

*Why it matters:* C30's own OMP comparison was descriptive and noisy; C31
cannot build a causal claim on the same weakness.
*Evidence needed:* cooled, interleaved, repeated arms; external host state;
pre-declared exclusions.

**Q9. Is speculation orchestration a larger lever than intra-layer overlap?**
What are the draft/verify width distribution, the cost curve of wider
verification, and the contribution of snapshot/rollback and the speculation
gate? Would scheduling or gating verification differently remove more wall
time than overlapping layer work?

*Why it matters:* verification is a first-class phase in the C30 ledger and may
dominate decode wall. Intra-layer overlap may be the wrong level of attack.
*Evidence needed:* width distributions, per-width cost, gate behaviour and
verify share from existing and new runs.

### D. Workload and concurrency

**Q10. What request-level concurrency is structurally available?** Under
`KV_SLOTS=1` and one live model state, what would safe concurrency require?
Is there measured concurrent demand, or is the real workload serial?

*Why it matters:* request multiplexing is an architectural change with a large
state-safety surface. It should not be assumed to be the answer before demand
and isolation costs are measured.
*Evidence needed:* archived real-agent trace analysis; state-ownership map;
no implementation initially.

**Q11. What workload is representative enough to accept an orchestration
change?** The six-request set exercises prompt, verify and decode modes
deterministically. Which additional prompt lengths, decode lengths, multi-turn
patterns and concurrency levels are needed before an adoption decision?

*Why it matters:* a change that helps a 561-token probe or a fixed pattern may
not help a real agent session, and vice versa.
*Evidence needed:* comparison of the qualification workload with the archived
real-agent distribution; a pre-declared stratified workload for adoption.

### E. Decision boundary

**Q12. What evidence would justify changing the architecture, and what would
falsify the current "measure first" stance?** Which measured result would make
an orchestration experiment clearly worth its complexity and risk?

*Why it matters:* without a stated decision boundary, C31 can accumulate
observations indefinitely or drift into implementation by inertia.
*Evidence needed:* agreed acceptance thresholds and a decision log entry per
candidate.

---

## 5. Constraints and invariants

### 5.1 Hard constraints

1. **No inference-semantic change** is implied by C31 research. Tokenisation,
   routing, attention, DeltaNet recurrence, MoE arithmetic and sampling remain
   as they are unless a separately approved experiment says otherwise.
2. **Ordered state stays ordered.** The layer residual chain, token order, KV
   visibility before score, DeltaNet conv/recurrence order, verify snapshot
   placement and accumulation order are correctness boundaries, not scheduling
   preferences.
3. **Bit-exactness is the default bar.** An orchestration experiment that claims
   no semantic change must reproduce the deterministic outputs exactly. Any
   deliberate change to accumulation order or numerical behaviour needs its own
   explicit equivalence protocol and approval; it is not covered by the default.
4. **One live model state.** The baseline is `KV_SLOTS=1` with a single mutable
   conversation state. Request-level concurrency must not be assumed safe.
5. **Envelopes only.** A top-level wall sum may include a parent envelope or a
   disjoint region, never parent plus child. Phase separation from C30d is
   retained: prompt, verify and decode are not pooled.
6. **Profiling is opt-in.** `Q36_EXEC_PROFILE=1` remains an observation mode,
   not a production dependency. Instrumentation must not change scheduling.
7. **`canonical.sh` is not authoritative.** Do not modify or rely on it for C31
   restoration.
8. **Supervised service changes only.** Any restart follows a recorded window,
   preserves the original binary/environment/observer, and restores the service
   afterwards.
9. **One experiment at a time.** Do not overlap service-affecting variables;
   host state and thermal drift would confound the result.
10. **No unmeasured adoption.** A candidate that cannot name the critical-path
    work it removes and the end-to-end metric it improves is not ready.

### 5.2 Soft constraints and measurement hazards

- The Apple M4 host is shared with other work; CPU availability, memory
  pressure and thermal state can drift.
- OMP and Accelerate pools are opaque from the engine's perspective; thread
  count is not evidence of core residency or useful occupancy.
- Expert pages are shared with the page cache; overlap can change fault
  behaviour without changing nominal compute.
- Instrumentation itself adds clock reads and boundaries; its cost must be
  measured, not assumed negligible.
- macOS public tooling cannot attribute P-core/E-core residency or all
  scheduling delays.
- The six-request workload is a qualification instrument, not a production
  trace.

---

## 6. Hypotheses

All hypotheses are provisional. A hypothesis is not a design decision. Each
must be testable and falsifiable, and may be retired or rewritten as evidence
arrives.

| ID | Hypothesis | Current status | Test / falsifier |
|---|---|---|---|
| **H1** | In pattern-style requests, most decode wall is speculative verification plus inter-forward/gateway glue, not instrumented S==1 decode. | **Partially supported, open.** C30 r2 decode coverage was 4.0% for pattern rows vs 55.0% for natural rows; verify is now separately measured but not yet reconciled per request. | Reconcile gateway decode wall against verify, decode and glue for every r2 row and additional rows. Falsified if ordinary S==1 regions dominate the residual. |
| **H2** | The MoE envelope is dominated by expert residency/page-fault and coordination costs as much as by row arithmetic. | **Open.** C30 measures the envelope and some subsets; it does not separate the interior causally. | Combine hold/subset timings, `Q36_MOE_PROF`, expert distributions and memory-pressure deltas. Falsified if gate/up + down arithmetic accounts for the envelope with little unexplained capacity. |
| **H3** | At least one C30 independent pair (for example shared expert with routed experts, or expert `e+1` readahead with expert `e` compute) can produce a net end-to-end gain after contention and coordination costs. | **Open.** Independence is catalogued; profitability is unmeasured. | Microbenchmark with a matched serial control, then a pre-registered end-to-end A/B. Falsified if overlap cost meets or exceeds the removed wall time, or if bit-exactness cannot be preserved. |
| **H4** | The OMP team has usable idle capacity while prompt SGEMM attention runs on Accelerate's pool. | **Open.** C30 records the SGEMM boundary and `workers=0`, but makes no claim about Accelerate's topology or idle capacity. | Occupancy/overlap experiment with explicit worker accounting. Falsified if the host is already saturated, or if overlap regresses the SGEMM path or the request. |
| **H5** | Speculation orchestration (verify width, gating, snapshot/rollback) is a larger lever than intra-layer overlap. | **Open.** Verify is now a first-class phase and C30c identified it as the dominant old decode gap. | Measure verify share, width distribution and per-width cost; compare with the best legal intra-layer overlap candidate. Falsified if verify is a small or width-insensitive share of wall. |
| **H6** | Request-level concurrency is not the first C31 target because the current single-state, `KV_SLOTS=1` design makes it a state-safety problem before it is a throughput problem. | **Working constraint, open.** No safe-concurrency or demand measurement exists. | Map state ownership and analyse archived demand. Falsified if cheap safe partitioning is demonstrated and concurrent demand is material. |
| **H7** | A single-sample A/B is insufficient on this host; only paired, repeated, cooled/interleaved comparisons can support an adoption decision. | **Working assumption.** C30 r1 and r2 overhead readings differed in sign and magnitude. | Characterise run-to-run dispersion before candidate testing. Falsified only if repeated measurements show negligible dispersion for the chosen metric, which the current evidence contradicts. |

---

## 7. Experimental acceptance criteria

These criteria apply to every C31 experiment. Experiment-specific criteria
must be written **before** the run and appended to the milestone record.

### 7.1 Correctness and semantic gates

1. The deterministic workload must produce **bit-identical outputs** unless the
   experiment has an explicitly approved numerical-equivalence protocol.
2. The C30 offline gate and the strict runtime gate must pass for the
   instrumented build, with no skipped assertions and no parent/child double
   count.
3. Any new ledger region must have one owner, a stated phase, and a clear
   relationship to its parent or subset. New counters must be reflected in the
   gate before they are used as evidence.
4. State validity must be demonstrated for prompt restore, verify
   snapshot/rollback and decode continuation, not only for fresh prefill.

### 7.2 Performance evidence

1. **Pre-registered primary metric.** Name one primary end-to-end metric
   (for example decode tokens/s, TTFT, or total request wall) and the phase
   metrics that explain it. Do not choose the metric after seeing the result.
2. **Paired, repeated, interleaved.** Compare arms on the same workload, in the
   same session, with order interleaved to reduce drift. The number of pairs is
   fixed before the confirmatory run; a separate pilot may size it but cannot
   serve as confirmatory evidence.
3. **Effect versus noise.** The default decision rule is that the paired 95%
   bootstrap confidence interval for the primary effect excludes zero and its
   lower bound exceeds the pre-declared minimum effect. A result inside the
   noise band is reported as inconclusive, not adopted.
4. **End-to-end confirmation.** A region-level improvement that does not move
   the request-level wall metric is a local observation, not an adoption.
5. **No hidden regression.** Prefill, decode, TTFT, verification and tail
   behaviour are reported separately. A significant regression in any phase is
   grounds to reject or redesign, even if the primary metric improves.
6. **Single-sample runs are screening only.** They may generate a hypothesis;
   they cannot accept an architectural change.

### 7.3 Resource and operational gates

1. Pre-declare acceptable limits for peak RSS, steady RSS, memory pressure,
   CPU consumption, page-cache behaviour and thermal state. Report the measured
   values, not only pass/fail.
2. Expert-residency and page-fault behaviour must be observed when an
   experiment changes overlap or readahead; a timing win that increases
   memory-pressure instability is not accepted by default.
3. The original service must be restored and health-checked after any
   service-affecting run. The restore configuration and hashes are archived.
4. One service-affecting variable at a time; no concurrent experiments on the
   same host.

### 7.4 Reproducibility and record

Every experiment records: commit, source and binary hashes, environment,
workload definition, raw timing/observer artifacts, analysis script, gate
result, comparison result, and the decision. The record lives with the
milestone entry and its artifact directory; this document links to it.

### 7.5 Decision outcomes

Each experiment ends in exactly one of:

- **Adopt** — evidence meets the criteria and the architectural change is
  authorised for implementation.
- **Reject** — evidence contradicts the hypothesis or the cost exceeds the
  benefit.
- **Park** — promising but blocked by a prerequisite, risk or missing
  measurement.
- **Refine** — the experiment was inconclusive or revealed a better question;
  a follow-up must be specified.

Acceptance is not the same as adoption. An experiment can meet its measurement
criteria and still be rejected on complexity, risk or operational grounds; that
reason must be recorded.

---

## 8. Method

C31 proceeds in evidence stages. These are not milestones and carry no dates.

1. **Understand (current).** Reconcile existing C30 evidence, build the
   legality/resource matrix, characterise measurement noise and decide which
   questions are answerable without new code.
2. **Targeted observability.** Only if a specific question cannot be answered
   from existing telemetry, add the smallest opt-in instrumentation that
   distinguishes the competing explanations. Preserve the C30 gates.
3. **Bounded micro-experiment.** Test one mechanism against a matched serial
   control, with correctness and resource checks, before any end-to-end claim.
4. **End-to-end paired A/B.** Apply the acceptance criteria to the real request
   workload, including the pre-declared stratified workload for adoption.
5. **Decide and record.** Adopt, reject, park or refine; update the observation
   and decision logs; do not leave an unrecorded architectural change.

No stage implies the next. A question may be closed as "not worth pursuing"
after stage 1.

---

## 9. Milestone register

**No C31 milestone is open at document creation.**

A milestone is opened only when all of the following exist:

- a single question from §4 with a written experiment brief;
- a named primary metric, expected direction and minimum effect;
- a legality/resource argument showing the experiment does not violate §5;
- a correctness and rollback plan;
- an identified evidence directory and analysis owner;
- an authorised service window if the experiment needs one.

Milestones are assigned in the order they are opened (`C31a`, `C31b`, …), not
pre-allocated. Each milestone entry will use this template:

```text
### C31x — <short title>
Question:
Hypothesis:
Inherited evidence:
Method:
Primary metric / minimum effect:
Correctness and resource gates:
Result:
Decision: adopt | reject | park | refine
Artifacts:
```

---

## 10. Current understanding agenda (not milestones)

These are analytical tasks that can start before any architecture change. They
are listed to keep the first pass honest, not to commit to an order or an
implementation.

- **A. Reconcile C30 r2 rows.** Connect gateway decode wall to prompt, verify,
  ordinary decode, sampling and glue for each request kind; quantify the
  residual and its variance.
- **B. Characterise verification.** Extract forward widths, verify-row counts,
  gate decisions and per-width cost from existing and archived traces; test H1
  and H5.
- **C. Interrogate the MoE interior.** Use existing hold/subset timings and
  `Q36_MOE_PROF` on a bounded diagnostic to separate residency/page-fault from
  row arithmetic; test H2.
- **D. Build the legality/resource matrix.** For each C30 candidate pair,
  record inputs, outputs, shared state, required ordering, contended resource
  and the measurement that would settle profitability; test H3 and H4.
- **E. Characterise measurement precision and workload validity.** Estimate
  run-to-run dispersion on the current host, compare the six-request workload
  with archived real-agent traces, and define the adoption workload; test H7
  and Q11.

Only C may require a service window. A–B, D and most of E can begin from
existing evidence.

---

## 11. Evidence register

| Artifact | Role |
|---|---|
| `docs/experiments/C30D_BASELINE_AND_QUALIFICATION.md` | Authoritative C30d design, qualification and phase-accounting rules |
| `docs/experiments/C30C_TASK_DEPENDENCY_MAP.md` | Task/dependency map and C30c runtime facts |
| `docs/experiments/C30D_INDEPENDENT_TASK_CATALOGUE.md` | 70-task independence catalogue with earliest valid execution points |
| `docs/experiments/C30D_TASK_CATALOGUE_SUMMARY.md` | Functional categories, mandatory order, candidate overlaps, remaining uncertainty |
| `docs/experiments/QWEN36_EXECUTION_ARCHITECTURE_AUDIT.md` | Architecture, ownership and telemetry limits (C30d paragraph predates r2) |
| `researchLogs/logs/c30d-runtime-r2-20261202/` | Qualified C30d runtime evidence, gate, comparison, per-region summaries and restore capture |
| `researchLogs/logs/c30d-runtime-20261202/` | Historical r1 evidence, retained for the correction record |
| `researchLogs/logs/c30d-baseline-20261201T065800Z/` | Pre-change baseline and running-binary identity |
| `researchLogs/logs/colibri-c12-workloads/c30d_workload.py` | Deterministic six-request qualification workload |
| `researchLogs/logs/colibri-c12-workloads/c30d_preflight.py` | Offline and strict runtime gate |
| `researchLogs/logs/colibri-c12-workloads/c30d_compare.py` | OFF/ON determinism, overhead and phase-separated accounting |

Commit references: `8ac2b3c5` (C30d instrumentation and qualification),
`7d544c11` (C30c/C30d research documents).

---

## 12. Observation log

| Date | Observation | Evidence | Implication for C31 |
|---|---|---|---|
| 2026-12-02 | C30d r2 qualified: 19 regions, phase-separated attention and DeltaNet, strict gate PASS (57 checks), outputs identical. | C30d qualification §4.1; r2 evidence directory | The ledger is trustworthy enough to start C31; no new instrumentation is automatically needed. |
| 2026-12-02 | Prompt attention on the qualification workload is almost entirely the SGEMM path; the engine-parallel prompt attention region is near zero. | C30d r2 compare/accounting | Pool composition (Q6/H4) is a real question; the old `pre_attn` view was misleading. |
| 2026-12-02 | Decode coverage is uneven: 4.0% of pattern decode wall vs 55.0% of natural decode wall. | C30d r2 compare | The decode residual must be explained before targeting decode orchestration; H1 is open. |
| 2026-12-02 | The C30 overhead A/B is single-sample and differed from r1 in sign/magnitude. | C30d qualification §4.1 | C31 must use paired, repeated designs; H7 is a working assumption. |
| 2026-12-03 | C31 established as a living research record; no milestone opened. | This document | Work starts with understanding, not implementation. |

---

## 13. Decision log

| ID | Date | Decision | Rationale | Status |
|---|---|---|---|---|
| D-001 | 2026-12-03 | Use C30d r2 as the C31 starting evidence, with C30 docs authoritative for C30. | r2 is qualified, phase-separated and bit-identical; r1 remains historical. | Active |
| D-002 | 2026-12-03 | Keep C31 as a living document with explicit observation and decision logs. | C31 is exploratory; conclusions must remain traceable as questions change. | Active |
| D-003 | 2026-12-03 | No architectural or scheduling change before a milestone is opened and its experiment is pre-registered. | Prevents implementation by inertia and preserves the C30 correctness contract. | Active |
| D-004 | 2026-12-03 | Retain phase separation and envelope-only accounting from C30d. | Pooling verify with prompt or parent with child produces invalid ratios. | Active |
| D-005 | 2026-12-03 | Default to bit-identical outputs for orchestration experiments. | Any arithmetic reordering is a separate numerical decision, not an orchestration side effect. | Active |
| D-006 | 2026-12-03 | Do not pre-allocate C31a/C31b; name milestones only when entry criteria are met. | The research questions, not a roadmap, should determine the sequence. | Active |
| D-007 | 2026-12-03 | Keep the original service restorable and run one service-affecting experiment at a time. | Host state, thermal drift and shared memory make concurrent experiments uninterpretable. | Active |

---

## 14. Change log

| Date | Change |
|---|---|
| 2026-12-03 | Document created; inherited C30 starting point, objectives, questions, constraints, hypotheses, acceptance criteria, method and empty milestone register established. |
