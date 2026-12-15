# Qwen native-serving transfer result

**Bounded cross-model evidence only; production remains unchanged.**
Target Qwen3.5-9B Q6_K/F32 via the qwen36 engine, RTX5080.
One same-build default-off/on sorting factor, two distinct prompt blocks.
Each block has two balanced fresh-process pairs; diagnostic timing is not
pooled with trace-free screening. All loaded DLL/runtime hashes were checked.

| Native prompt tokens | Baseline sampler/request fraction | Baseline decode tok/s | Candidate decode tok/s | Request-rate paired changes | Greedy control paired changes |
|---:|---:|---:|---:|---|---|
| 51 | 63.94% | 28.11 | 67.12 | +130.30%, +129.63% | -0.29%, +0.02% |
| 1437 | 51.70% | 27.96 | 67.56 | +85.40%, +86.49% | +0.16%, +0.35% |

## Latency, setup and memory

Medians across two processes per arm; request p95 is empirical with n=2.
Process startup uses warm OS/driver caches. GPU memory includes desktop allocations.

| Prompt tokens | Radix | Startup s | TTFT ms | Request p95 s | Native prefill processing tok/s | Engine peak RSS MiB | Sampled total GPU used MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 51 | 0 | 5.966 | 56.06 | 1.171 | 1581.0 | 2645.2 | 8760.2 |
| 51 | 1 | 5.947 | 35.07 | 0.510 | 1589.5 | 2645.1 | 8763.4 |
| 1437 | 0 | 5.943 | 330.72 | 1.457 | 4679.3 | 2645.0 | 9553.8 |
| 1437 | 1 | 5.944 | 309.64 | 0.781 | 4683.2 | 2645.2 | 9552.5 |

## Preservation, cost and failures

All four complete pairs agree on emitted output hashes, sampled token hashes,
generated/prompt counts, limit/stop behavior and sampler RNG draw counts.
Weights, model depth, context cap, prefix policy, seed and loaded backend
remain matched. This is not an independent final RNG-state or full-vector
forward comparison. Original/ref and candidate sampler oracles passed
1612 draws each with the serving compiler flags.

Cost: 11 total starts including one rejected setup;
diagnostic wall 16.71s, screen wall 63.76s.
Build/setup total was not fully instrumented; observed compiler/oracle
commands sum113.91s (rounded), separately from finalization. No sum of
overlapping host/GPU timing is presented as an end-to-end speedup.

Failures retained: CP1252 staging decode, cmd setup quoting and missing
CUDA profiler header blocked fresh backend building. Private copies of
the retained reference backend/runtime were selected and hashes verified.
An initial launch omitted COLI_CUDA=1; activation guard rejected it after
warmup with zero measured requests. The version2 plan explicitly allowed
one setup-replacement start, retaining that negative record.

## Limits and next action

- One recipient/model/hardware/quantisation, full-sort sampled regime only; no universal nucleus gain
- Native protocol latency, not HTTP/OpenCode/full-agent latency; public synthetic prompt bytes are fixed
- Desktop left active, no physical GPU exclusion; greedy controls diagnose but cannot eliminate drift
- Retained backend source revision unknown; this is not a freshly compiled integration-base CUDA backend
- No full-vector forward-state comparison or task-quality/tool/cancellation/API regression in this trial
- Prefill interval wraps q36_serve_start, including native tokenization/setup, not pure GPU prefill kernel time
- Native decode tok/s includes sampling; inter-DATA intervals are not guaranteed individual token ITLs
- Request empirical p95 has only two observations per arm; inter-DATA intervals are correlated, not independent population-tail samples
- Load time is fresh-process startup with warm OS/file/driver caches, not a controlled cold-cache or power-cold measurement
- GPU used memory is device-wide and sampled at nominal50ms; exact process VRAM allocation peak unmeasured
- Peak RSS is the engine working-set high-water; private bytes are sampled, no helper children expected
- Unknown aggregate workload weights and other models: no aggregate gain or saved engineering-hours claimed
- Configured full-suite G5, held-out G3 and retained shared implementation G4 are pending

Next: held-out prompt/context and a second source-compatible Qwen3 model
only if these gains justify cost. Then shared default-off source integration
and configured G4/G5 regression before review/promotion. Do not add these
gains to Dory's historical percentages. Rollback remains NO_CHANGE: installed
runtime/configuration and Dory source were not edited.
