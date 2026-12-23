# Held-out Qwen confirmation and candidate-on profile

**Scoped context/prompt/seed confirmation; no production/default change.**
Same pinned Qwen3.5-9B/Q6_K/F32 engine and backend, seed73 (pilot42).
Two blocks were preregistered; only the 263-token block completed two AB/BA
pairs. The 2,083-token block was rejected at capacity 2,048 and cancelled.
Separate candidate-on profiling preserves the trace-free candidate trajectory.

| Native prompt tokens | Paired native request-rate changes | Greedy control changes | Candidate sampler/request | Candidate sampler/decode |
|---:|---|---|---:|---:|
| 263 | +122.15%, +123.08% | +0.25%, +0.52% | 16.06% | 19.57% |
| heldout_long: rejected at 2,083 | No candidate timing; cap 2,048 | cancelled | not measured | not measured |

## Residual opportunity and stopping decision

The post-change wall decomposition is measured separately from performance
pairs. Do not compare candidate-on held-out fractions with pilot baseline
fractions as if they were matched workload replicates. Do not label the
decode remainder as GPU duration or add overlapping CPU/GPU counters.

- heldout_mid (263 tokens): measured sampler 0.0867s, prefill/setup 0.0965s, decode remainder 0.3563s. Full elimination of remaining sampler work has only a conditional 19.13% request-gain ceiling.

Prioritize retaining/reviewing the exact shared host mechanism and G4/G5
correctness/lifecycle regression over a device-sampling rewrite. New kernel
work needs an actual residual breakdown, not the total decode remainder.
No new kernel, reduced precision, cache policy, offload setting or larger
batch was combined in this confirmation; no interaction gain is inferred.

## Cost, preservation and limits

New campaign: 6 starts (cap10), 38.25s screen + 7.48s diagnostics.
Postprocessing and preservation-check wall time are not included in those
native experiment durations; no fully instrumented total developer-cost claim.
The long input was rejected at2083 native tokens against cap2048. It was
not trimmed/retried and its remaining starts were cancelled. One explicit
partial continuation profiled only the completed263-token block; this is
not a full long-context or whole-G3 pass.
No build, install, model copy, retry or prior-ledger reset. Full raw native
timings/pairs are retained publicly; private stderr and memory timelines
are content-hashed. Every owned worker must exit before the next starts.

- New contexts/prompts/seed on one Qwen3.5-9B model, not held-out architecture/hardware/precision
- Same retained CUDA backend source revision remains unknown; hashes match
- Native protocol, not HTTP/agent latency; desktop coexistence, not physical exclusion
- Two paired process repetitions per block; no population confidence interval
- Only candidate-on profiled on held-out inputs; pilot baseline fractions belong to different workloads
- Decode remainder is a wall interval including forward/transport; it is not measured GPU kernel time
- The CPU-sampler elimination ceiling excludes possible transfer/synchronization effects of device sampling; those are unisolated
- No full-vector forward-state, cancellation/tool/API or configured G5 regression qualification
