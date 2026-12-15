# Retained shared sampler qualification

**Shared source implemented default-off; bounded G4 path gates passed. No installation or G5 claim.**
Source commit `dd513f205872908436e8fc001652ec0d47bc61d0` retains the measured helper
without the prototype's profiling wrapper. Only two sorting call sites
change; expf, FP64 mass/CDF, RNG, ties, greedy and logit dump are retained.
The environment registry/docs and normal C/Python regression hooks include
the startup selector. Source equivalence permits only include placement
and LF/CRLF transport; no equation/layout relaxation.

## Exact CPU gates

- Independent sampler oracle:1612/1612 draws for unset,1,other.
- Complete rank/edge/fallback/OOM/DAZ/TLS/RNG-state checks:609 checks,
  zero failures for each startup state with the actual serving flags.
- Native host and actually loaded CUDA/runtime artifacts are hash-pinned.

## Retained native radix × prefix four-corner check

Same263-token prompt/seed73, warmup and greedy/sampled sequence. Prefix1
must actually restore/reuse263 prompt positions; prefix0 must not.
All cells match the pinned prototype's output hashes/counts/stops.
Actual default (selector absent) and explicit0 both retain the reference.
This does not infer model RNG-state inspection from output hashes.

| Prefix | Radix selector | Sampled request s | Decode tok/s | Actual prefix reuse |
|---:|---|---:|---:|---|
| 0 | unset | 1.1836 | 29.47 | False |
| 0 | 1 | 0.5372 | 72.78 | False |
| 1 | 1 | 0.4467 | 72.14 | True |
| 1 | 0 | 1.1141 | 28.81 | True |

Radix latency savings: prefix0 0.646472s; prefix1 0.667368s.
Difference of latency savings: +0.020896s.
Saturated 2x2 has no residual degrees of freedom. Report latency contrasts; reciprocal throughput interactions need not indicate algorithmic synergy.

Cost: source build/CPU gates 68.94s; four model starts/native campaign 31.75s. No prior-ledger reset, retry or GPU compiler overlap.

## Limits and rollback

- one model, hardware, seed/context and full-sort regime
- retained backend binary source revision remains unknown
- no full-vector forward-state or model RNG-state dump
- GPU memory is sampled device-wide including desktop; process peak RSS does not isolate scratch
- full API/tool/cancel/configured G5 and reviewed integration remain pending

Rollback: leave DORY_CPU_SAMPLE_RADIX absent/0 for unchanged qsort;
revert isolated source commit if review rejects. Installed files unchanged.
Next gate is G5, not default promotion. Do not combine these contrasts
with pilot/held-out rates as pooled replicates.
