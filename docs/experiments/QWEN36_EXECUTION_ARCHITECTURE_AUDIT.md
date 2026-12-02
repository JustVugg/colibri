# Qwen3.6 serving execution architecture audit

**Status:** Baseline map and observability gap analysis
**Date:** 2026-11-29
**Scope:** IQ2_XXS CPU serving on the canonical Apple M4 host. This is an
architecture audit, not an optimization verdict.

## 1. Execution graph

```text
HTTP request
  ├─ gateway parse / validation / chat template / tokenize
  ├─ scheduler admission ────────────── queue boundary
  ├─ prefix match and snapshot restore ─ state validity boundary
  └─ engine submission
       ├─ embedding
       ├─ prefill: prompt chunks, in token order
       │    └─ per layer (strict residual dependency)
       │         ├─ RMS norm
       │         ├─ DeltaNet OR full attention
       │         ├─ residual + RMS norm
       │         ├─ router → shared expert + routed top-k experts
       │         └─ residual
       ├─ final norm / lm head / sample first token
       └─ decode: repeat the same stateful layer graph once per token
            └─ stream output → gateway → client
```

The next layer depends on the preceding residual; a token also depends on all
prior KV and DeltaNet state. Consequently, ordinary decode is not a pipeline
of independently executable layers. Parallelism inside one layer must finish
before the residual makes the next layer runnable.

## 2. Persistent artifacts and ownership

| Artifact | Producer | Consumers | Lifetime / boundary |
|---|---|---|---|
| Token IDs, chat template | Gateway | tokenizer, prefix matcher | per request |
| Prefix record / snapshot | Engine | later matching request | exact-token and state-validity boundary |
| K/V cache, fp16 | attention layer | later attention steps in that layer | per conversation; head-major `[KV head][time][dim]` |
| DeltaNet conv/recurrent state | DeltaNet layer | next token in that layer | per conversation; strict token order |
| Residual activations | each layer | immediately following norm/layer | one forward; not generally reusable |
| Router choices and top-k weights | router | current MoE block | one layer/row; only reusable within that block |
| Expert slots / mmap pages | pilot + demand loader | routed MoE calls | cache lifetime; protected by slot holds |
| OpenMP scratch (scores, expert activations) | worker region | same layer call | per model/thread; must not cross workers |
| Device tensors / tier queues | placement layer | selected dense or expert calls | device residency and submission/join boundary |

The artifact table rules out a generic “cache intermediates” strategy. Prefix
state and expert pages have cross-step value; residuals, routing outputs and
attention scores normally do not.

## 3. Where work is parallel versus ordered

### Ordered critical path

- Gateway admission and engine ownership are serialized for mutable model
  state.
- Layer order, residual additions, token order, KV writes and DeltaNet state
  updates are ordered.
- Attention score → softmax → value accumulation is ordered by dependency.
  Exact context accumulation is also chronological per head.
- MoE routing precedes expert selection. The final expert accumulation uses a
  defined order to preserve numerical behavior.
- Device calls have issue/take or join boundaries; a device is not presumed
  faster merely because it is available.

### Concurrent work already present

- Dense projections and many norm/vector loops divide output rows across OMP.
- Decode attention divides query heads; prefill uses row/head work and the
  adopted SGEMM path.
- Decode MoE parallelizes gate/up rows and down rows across routed experts;
  its activation and final accumulation form serial boundaries.
- Prefill groups rows by expert and can use device tiers; the PILOT thread
  asynchronously predicts/prefetches expert pages.
- Optional GPU/Vulkan placement is guarded: unsupported/nested OMP calls fall
  back to CPU, and the trunk placement probe rejects a GPU that loses to CPU.

## 4. Current host and worker facts

`sysctl` reports an Apple M4 with 4 performance and 6 efficiency cores.
The canonical service explicitly uses `OMP_NUM_THREADS=6`. That override
bypasses `omp_tune.h`, whose Apple policy otherwise selects performance-core
threads to avoid slow workers pacing barriers.

`ps -M` confirms the engine currently owns a six-thread process team, but
macOS's public `ps` output does not expose stable thread IDs or core residency.
Therefore, it cannot prove which workers ran on P versus E cores, nor quantify
per-thread useful work.

This makes worker topology a first-class experimental variable, not a
background assumption. It may also explain why long, sequential cold A/B
experiments drifted: CPU residency/thermal state can affect every phase at
once.

## 5. What existing telemetry establishes

`COLI_TIMERS=1` plus the passive observer measures:

- request preparation, queue wait, submission and first-output boundaries;
- prefix/snapshot outcomes;
- embedding and prefill chunks;
- aggregate prefill/decode time for DeltaNet, attention, MoE and lm head;
- DeltaNet subphases;
- optional prefill MoE hold, compute and activation totals;
- gateway/engine RSS plus coarse process CPU and host load.

This is sufficient to identify phase-level critical-path movement and to
reject a claimed improvement that regresses real requests.

## 6. What existing telemetry cannot establish

It cannot distinguish:

1. useful worker computation from implicit OpenMP barrier/scheduling time;
2. worker imbalance from an evenly slow memory-bound loop;
3. cache/TLB/page-fault stalls from CPU arithmetic while inside a timed phase;
4. device queueing, transfer, device execution and join time for each call;
5. PILOT useful overlap from demand-load blocking;
6. P-core/E-core residency or thermal throttling on macOS;
7. cross-request contention at a resolution finer than the observer's
   five-second process samples.

Process CPU below available cores means only that the process did not consume
CPU; it does **not** identify why. Conversely, full CPU does not prove useful
work—spinning workers are possible.

## 7. Proposed evidence sequence (before another optimization)

### C30a — passive topology baseline (complete; descriptive)

Keep serving unchanged and tag observer runs with the explicit OMP setting.
During an authorized controlled window, compare cooled, interleaved OMP=4,
OMP=5 and OMP=6 real-model arms at matching prompt/context sizes. The purpose
is not to maximize threads; it is to determine whether six workers improve
the whole request on this 4P+6E host. Record phase time per decode token,
prefill time, host CPU and memory-pressure state.

The cooled four-arm baseline completed with OMP=6 descriptively fastest
(11.882 tok/s versus auto 11.348, OMP=4 11.217 and OMP=5 11.167), but has one
fixed-order sample per arm and materially changing VM state. This is not an
adoption verdict. The precise per-arm prefill/decode record and validity
history are in `phaseC30_worker_topology_verdict.txt`.

Do not infer core placement from thread count alone. If a privileged host
profiling facility is available, collect it separately; it must not be part of
normal real-agent observation.

### C30b — opt-in engine work-accounting trace

If C30a leaves a phase ambiguous, add `Q36_EXEC_PROFILE=1`, disabled by
default, only around the dominant OpenMP regions (decode attention, decode
MoE, and their prefill counterparts). For each region emit:

- wall span;
- participating worker count;
- sum/min/max explicit loop-body time per worker;
- `workers × wall - sum(work)` as *unassigned capacity*.

“Unassigned capacity” is deliberately not called waiting: it includes
barriers, scheduling delay and profiler boundary effects. The loop-body time
also includes memory stalls, so hardware counters remain necessary to call a
region compute- versus memory-bound.

Use per-thread slots and one reduction after the region—no atomics in the
inner loop—and append request-scoped aggregates through the existing `STAT`
timing channel. Extend the observer only after this schema exists.

### C30c — task and dependency map (complete, investigation only)

The full catalogue and dependency map is `C30C_TASK_DEPENDENCY_MAP.md`
(2026-12-01): every prefill and decode task with inputs, outputs, shared
state, prerequisites, completion requirements and dependency class; layer-
and token-level graphs; independent-but-sequential work; early-available
inputs; overlap assessment for master serial duties, expert loading, memory
preparation and cache operations; and granularity limits. It also resolves
four open questions: decode runs forwards of width 1..6 because prompt-lookup
speculation is on by default; the per-request `decode_*` timers cover only
S==1 forwards, so verify time appears only as the gap to the gateway decode
wall (1–99 % of it over 111 turns, median 62 %, correlation 0.965); verify MoE
has no `exec_*` region; and the `XPRE_MOE` hook is compiled out by include
order (`ggml_quants.h` is reached at `qwen36.c:113`, before the hook
declarations and define at 126–130), not by anything IQ2-specific. IQ2_XXS
expert loading is zero-copy mmap whose page faults land inside the expert
matmul.

The first measurement this map calls for — instrumenting `moe_gq_run` so
prefill and verify MoE are visible — is a code change and needs an authorised
maintenance window; it was not made here.

### C30d — MoE observability completion (implemented, offline-qualified)

C30d closes the MoE blind spot left by C30b/C30c without touching scheduling,
worker allocation or kernel mathematics.

**Corrected root cause.** The C30c map said the `XPRE_MOE` hook was compiled
out only by include order. That was incomplete: `GQ_F8_ON` is defined only
under `__AVX2__ && __FMA__ && __F16C__` (`ggml_quants.h:2817`), so on the arm64
host the whole `GQ_F8_ON` branch containing the hook (`:3292`) does not exist.
The include order (`st.h` before the define) was a second, latent defect; it is
fixed by moving the hook declarations and `#define Q36_EXEC_MOE_HOOKS 1` above
`#include "st.h"`.

**Design.** The routed-expert row kernels are shared with the dense trunk
(`gq_matmul` at `qwen36.c:2548`), so a hook cannot simply hard-code a MoE
region. `q36_exec_moe_enter(region)` sets a caller-selected region (default
`-1`); `q36_exec_moe_active()` is true only when profiling is armed *and* a MoE
caller selected a region. The two architecture-independent row loops —
`gq_matmul_act` (`o < O`) and `gq_matmul2_act` (`r < 2O`) — now have the same
per-thread body accounting as the x86 f8 loop, with identical row kernels and
static partition. Dense callers leave the region unset and take the original
loop unchanged.

**Region ledger (16).** Existing: `pre_attn`, `dec_attn`, `pre_dn_conv`,
`pre_dn_rec`, `dec_dn_rec`, `pre_moe`, `dec_moe_gu`, `dec_moe_down`,
`dec_moe_matmul`. Added: `verify_moe`, `verify_moe_whole`, `verify_moe_hold`
for speculative verification; `pre_moe_whole`, `pre_moe_hold` for prompt
prefill; `dec_moe_whole`, `dec_moe_hold` for ordinary decode. Verify and
prefill are separated by the engine's exact `g_q36_prefill_timing` signal
(set only around the prompt forward), not by forward width. `dec_moe_matmul`
carries the S==1 generic fallback when the decode kernel declines, so decode
work is never mislabelled as prefill. Parent and child share no ledger slot:
only the envelopes may enter a top-level wall sum.

**Qualification.** `c30d_preflight.py` passes 36 offline checks: include
ordering; enum/emit agreement; three source hook sites (x86 f8 + two generic)
and exactly two in arm64-preprocessed code owned by `gq_matmul_act` /
`gq_matmul2_act`; single-owner envelopes; hooked/plain loops calling the same
row kernel; a clean scratch build (only pre-existing cblas deprecation
warnings); the header compiling without the hook define; and the model
invariants (IQ2_XXS, 40 layers, 256 experts, topk 8, inter 512).

The runtime gate (`--jsonl`) is strict. It requires positive evidence in one
request of prompt prefill, ordinary decode and speculative verification, the
full telemetry for every mandatory region, multi-threaded worker accounting,
parent/subset ordering, the 40:10 MoE/attention call ratios and a complete
decode ledger. A missing mode, region, key or relation fails qualification.
Runtime activation, overhead measurement and the accounted+unaccounted
reconciliation need a restart and remain pending a supervised manual run; the
live server was not restarted or contacted.

### C30c-1 — resource-specific diagnostics

Run only after a phase/work-accounting signal:

- expert-heavy: enable existing `Q36_MOE_PROF=1` on a bounded diagnostic;
- device candidate: separate issue/transfer/execute/join timing, not just
  aggregate wall time;
- suspected paging: collect macOS VM-pressure/page counter deltas externally
  in a bounded run;
- suspected core topology: use a privileged platform profiler, never a
  per-request production dependency.

## 8. Decision rule

No distribution, caching or GPU offload is a candidate merely because it can
run concurrently. It must remove measured critical-path work, preserve the
state/numerical contract, and improve a cooled, interleaved real-model
comparison. Until C30a establishes the worker baseline, new isolated kernel
work is lower priority.
