# C-series interaction experiment feasibility

**Status:** design note; no autotuner and no configuration change
**Date:** 2026-11-29

## Feasible, but not as an unconstrained permutation search

The serving stack already exposes configuration boundaries suitable for controlled
experiments: a launcher can record an explicit environment manifest, model hash,
binary hash, cache policy, OMP policy and workload hash alongside the existing
request/host observer records. C30b adds worker-region evidence that can explain
why a combined arm moves a phase, rather than treating a changed tok/s value as
a causal explanation.

An exhaustive search is not credible. It would combine thermal/order drift,
disk-cache state, correctness gates, and interactions whose number grows
exponentially. It also risks treating an experiment-only fallback as a runtime
autotuning knob. The correct future shape is a small, pre-registered,
fractional-factorial interaction study after C30 establishes a repeatable worker
baseline.

## Candidate inventory and constraints

| Candidate | Scope / numerical contract | Current status | Interaction eligibility |
|---|---|---|---|
| `Q36_ATTN_SGEMM` | prompt attention; tolerance contract, may change argmax | adopted default | Reference plus explicit scalar fallback only; do not pool output hashes across arms |
| `Q36_EXPERT_DEC1` | multi-row/prefill routed-expert matmul; bit-exact | adopted default | Eligible; primarily prefill-MoE interaction |
| `Q36_EXPERT_FUSE` | S=1 expert rows; bit-exact | adopted default | Eligible; primarily decode-MoE interaction |
| `Q36_ATTN_GQA_TILE=2` | ordinary S=1 full attention; bit-exact | opt-in, serving verdict inconclusive | Eligible only after C30 worker baseline; excludes ring/window/mux forms by design |
| `OMP_NUM_THREADS` / native auto | runtime worker policy | active C30 question | Experiment factor, not a persistent optimization decision |
| `Q36_MTP` | speculative execution | measured negative | Excluded unless a new mechanism changes its cost model |
| `Q36_ATTN_ROWBLOCK` | prompt attention; bit-exact | negative | Excluded from ordinary screening |
| `Q36_HYBRID_GB` | resident expert copies | no steady-state value | Separate memory-pressure study only |
| `Q36_EXP_I8`, device tiers | altered arithmetic or device/state boundary | not qualified for canonical CPU path | Separate correctness and resource studies, never mixed into first interaction screens |

Prefix/disk-cache configuration, model quantization, context cap, MTP state,
sampling, multiplexing, and device chain are **blocking controls**, not
factorial knobs. Each comparison needs the same setting or its own dedicated
study.

## Suggested later sequence

1. Finish C30b and replicate topology in reverse order with measured profile
   overhead. Do not choose per-region thread counts yet: OpenMP's global team
   and nested regions make an apparent local win potentially harmful elsewhere.
2. If C30b identifies a stable work-imbalance signature, test one targeted
   scheduling or team-policy change with a correctness gate and cooled,
   interleaved paired design.
3. Only then screen the small compatible set: current defaults versus one
   fallback at a time, followed by the `GQA tile-2 × worker-policy` interaction.
   Use paired blocks and reverse ordering, not a one-pass Cartesian product.
4. Promote a combination only when it improves its named critical-path phase,
   preserves the applicable numerical contract, and survives replication.

## Role of C30b

`Q36_EXEC_PROFILE=1` is measurement, not a scheduler. It reports loop-envelope
wall time, participating workers, worker-body min/max/sum and unassigned
capacity. The latter is not waiting time: it includes runtime scheduling,
barriers, memory/page stalls and profiler boundaries. A profile signature can
prioritize a targeted interaction (for example, GQA task granularity with a
worker policy), but cannot prove core residency or prescribe asymmetric
allocation without a platform profiler and a measured scheduling candidate.
