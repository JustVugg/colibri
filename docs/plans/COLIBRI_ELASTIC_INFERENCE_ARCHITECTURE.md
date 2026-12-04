# Colibri Flock: Elastic Heterogeneous Inference Architecture

**Status:** Proposed architecture / implementation plan, not implemented or benchmarked  
**Date:** 2026-12-03  
**Target:** `docs/plans/COLIBRI_ELASTIC_INFERENCE_ARCHITECTURE.md`  
**Baseline:** [`kreem22/colibri`, `feature-IQ2_XXS`](https://github.com/kreem22/colibri/tree/feature-IQ2_XXS), inspected tree `c4f968a688bc031667b3dec1b146830bca58fd53`

## 1. Vision

A Colibri host should be able to acquire and release computational resources from authorised devices at runtime. A phone, desktop, laptop or workstation becomes a worker contributing CPU, GPU, memory and storage. The host remains the model authority, inference coordinator and public API endpoint. Clients do not need to know the physical execution topology.

The fundamental abstraction is not a remote model server, but a remote execution resource. A model component has a stable identity and no permanent physical address. An inference has logical state independent of its execution location. Connecting a device may improve capacity, throughput or latency; it must not silently change model semantics. Disconnecting a device may pause inference but should not destroy committed progress.

Cluster mode is opt-in at serve startup. Membership is dynamic thereafter. Standalone mode remains unchanged. A host-only fallback is mandatory when feasible; when physical resources cannot support even paged execution, suspend rather than pretend recovery is possible.

## 2. Repository evidence and reuse strategy

The inspected branch already contains relevant infrastructure. The tree and selected source headers were read; no build or live hardware test was performed. The tree identifier above is not asserted to be a commit SHA.

| Existing source | Evidence and proposed reuse |
|---|---|
| [`c/qwen36_tier.h`](https://github.com/kreem22/colibri/blob/feature-IQ2_XXS/c/qwen36_tier.h) / `.c` | Header documents CUDA expert residency, heat-driven promotion, asynchronous issue/take, CPU misses, placement by component and layer, GGUF formats, DeltaNet state get/set. Extend these concepts to remote nodes, not the CUDA-specific implementation wholesale. |
| `c/qwen36.c` | Candidate integration point for routing, decode, prefill, state and fallback. Exact call sites require audit. |
| `c/backend_metal.mm`, `c/backend_cuda.cu`, `c/backend_vulkan.c` | Existing backend source files; qualify operation and quantisation support separately. |
| [`c/backend_gpu_compat.h`](https://github.com/kreem22/colibri/blob/feature-IQ2_XXS/c/backend_gpu_compat.h) | Existing CUDA/HIP compatibility pattern. Header explicitly distinguishes compile support from hardware-verified behaviour. |
| [`c/Makefile`](https://github.com/kreem22/colibri/blob/feature-IQ2_XXS/c/Makefile) | Native Windows MinGW x86-64/AVX2 branch, macOS ARM/NEON and Linux ARM paths observed. Android NDK build needs explicit qualification. |
| `c/gguf.h`, `c/compat_prefetch_win.h`, `c/build_cuda.bat` | Candidate weight and platform adapters; filenames observed, internals not audited. |
| `c/tests/test_qwen36_tier_{multidev,replan,withdraw,rollback,promote,stream,host_pool}.c` | Existing test assets to inspect and extend; presence does not establish passing tests. |
| `c/tests/test_qwen36_iq2_dispatch_fallback.c`, `c/tests/test_iq2_xxs_metal.c` | Candidate quantisation qualification fixtures. |

Important existing contract: `qt_issue()` identifies GPU-handled experts, while `qt_take()` returns failure without modifying output when collection fails; the header instructs callers to stop inference because those experts were not computed locally. Flock must preserve this fail-closed behaviour and introduce explicit retry/recovery above it, rather than accepting partial expert sums. Existing DeltaNet get/set state functions are useful seams but do not establish recoverability after abrupt device loss.

The current CUDA tier is not a network protocol. Do not pass remote node IDs as CUDA ordinals, or assume a remote worker can dereference host pointers. Preserve local fast paths and introduce a transport-neutral component execution interface. Inspect existing code before naming or creating modules; no duplicate routing, quantisation or model implementation.

## 3. Logical architecture

```mermaid
flowchart TB
  B[Brewer] --> H[Colibri host API]
  C[Other clients] --> H
  H --> I[Inference and checkpoint manager]
  H --> S[SHIFT coordinator]
  I --> P[Component placement and scheduler]
  S --> P
  R[Authenticated node registry] --> P
  W[Canonical model store] --> P
  P --> L[Host CPU and Metal]
  P --> A[Android worker CPU and Vulkan]
  P --> D[Windows worker CPU and CUDA]
  A --> T[Resource and execution telemetry]
  D --> T
  L --> T
  T --> P
```

The host owns tokenizer, model graph, sampling, request IDs, committed token history, placement epochs, admission and recovery. Workers own bounded local allocations, weight cache, kernel dispatch, execution queues and explicitly leased runtime state. Workers need not expose a chat API or independently sample tokens. The host itself implements the same logical execution contract through a local adapter without network serialization.

## 4. Platform-independent execution contract

```mermaid
flowchart TD
  M[Shared model semantics] --> E[Component execution contract]
  E --> L[Local adapter]
  E --> R[Remote transport adapter]
  L --> K[Native kernel dispatcher]
  R --> W[Worker dispatcher]
  W --> K2[Worker native kernels]
  K --> MC[Metal or CPU]
  K2 --> WC[Windows CUDA or CPU]
  K2 --> AC[Android Vulkan or CPU]
```

Separate operating-system kernel services (mapping, threads, sockets) from numerical kernels (GEMV, GEMM, expert FFN, attention). Reuse portable C and architecture-specific vector kernels when supported. A worker advertises a tuple of operation, quantisation, layout, shape limits, activation dtype, backend and state schema, not simply a GPU name.

Proposed conceptual interface (not existing ABI):

```c
// Opaque handles; no process pointers cross the network.
status provision(component_manifest, content_hash, residency_policy);
status execute(operation_descriptor, input_buffers, execution_context, result);
status export_state(session_id, component_id, committed_step, state_blob);
status import_state(state_blob, placement_epoch);
status release(component_id, lease_id);
status query_resources(resource_snapshot);
```

Execution context includes model digest, session ID, request ID, step, microbatch, component ID, epoch, attempt ID, deadline and cancellation token. Every tensor descriptor carries dimensions, strides or canonical contiguous layout, dtype, byte length, quantisation format and version. Validate integer arithmetic and bounds before allocation. Reject unsupported combinations explicitly; never silently reinterpret IQ2_XXS as another format.

## 5. Component model and execution boundaries

| Component | Weight identity | Mutable state | Initial placement policy |
|---|---|---|---|
| Routed MoE expert | Model/layer/expert plus gate/up/down tensors | None across tokens | First remote target |
| Shared expert | Model/layer/shared ID | None across tokens | Host initially |
| Router | Model/layer/router | None across tokens | Host initially; preserve top-k and weights |
| DeltaNet projections | Model/layer/projection | None for projection alone | Later remote target |
| Complete DeltaNet block | Model/layer/block | Recurrent state, convolution ring, positions | Later, after checkpoint qualification |
| Attention block | Model/layer/block | KV cache, position metadata | Later, after state migration qualification |
| Embedding / output head | Model/tensor | Normally none | Optional after measurement |
| Contiguous layer group | Ordered component manifest | Union of constituent state | Alternative for reducing network boundaries |

A component ID must include layer identity; expert 17 in one layer is not expert 17 in another. A component may have multiple replicas but one authoritative mutable state owner per session and epoch. Immutable weights may be shared across sessions. Component granularity should be large enough to amortize RPC overhead, but small enough to permit useful placement. Model-specific fusion must remain valid; do not split a fused operation without a qualified equivalent.

## 6. MoE remote execution

```mermaid
flowchart TD
  X[Hidden activation] --> R[Host router and top-k selection]
  R --> G[Group selected experts by execution node]
  G --> M[Host expert batch]
  G --> A[Android expert batch]
  G --> D[Windows expert batch]
  M --> V[Validate complete result set]
  A --> V
  D --> V
  V --> O[Canonical weighted reduction]
  O --> N[Next model operation]
```

Send the activation once per node per layer/batch where possible, with selected expert IDs and token indices. Each worker executes only its assigned experts, using locally provisioned weights. Return per-expert outputs initially so the host can preserve reduction order and validate completeness. Later qualify worker-side partial reduction as a distinct numerical mode. Local CPU work can overlap remote calls. Never change router top-k or substitute a different expert because a node is slow.

For prefill, group tokens by expert and batch operations while respecting memory limits. For decode, minimise serial network boundaries. A remote expert miss can be retried on another qualified replica or host from canonical weights. If the layer has already mutated state, use the transaction rules below. Deduplicate results by operation ID and attempt; accept exactly one result per selected expert.

## 7. Memory, residency and provisioning

```mermaid
flowchart TD
  C[Canonical GGUF or model store on host] --> S[Worker content-addressed disk cache]
  S --> P[Mapped or paged CPU weights]
  P --> R[Preferred resident CPU weights]
  R --> G[GPU resident buffers where supported]
  G --> E[Execution]
  P --> E
  E --> T[Heat and memory pressure telemetry]
  T --> R
```

Each worker has independent physical memory and storage. Network-connected memory is not coherent unified RAM. The host assigns component identities; each worker decides how to realize a permitted residency policy within a lease budget.

- Canonical source: retain the complete immutable model on host-accessible storage. Never make a worker the only source of a weight.
- Provision once: content-addressed manifest, chunked resumable transfer, SHA-256 verification, atomic publication, cache reuse across reconnects. Do not send weights with each token.
- Preserve original GGUF block bytes and tensor metadata; derive backend-specific packed representations locally, keyed by format, kernel version and model digest.
- Disk-backed: map read-only files where supported; use bounded reads if mapping is unsuitable. Mapping does not imply RAM residency or GPU visibility.
- Preferred resident: hot weights retained in managed buffers or OS page cache. Hard pinning is optional, bounded and platform-qualified; it is not a promise of permanent residency.
- GPU resident: account for device allocations, staging, synchronization and duplicated CPU copies. Unified memory must not be counted twice.
- Eviction: only unleased buffers; active operations retain references until completion or cancellation. Use hysteresis and bounded background prefetch. Avoid SSD/flash thrashing and excessive writes.

Memory admission per node: OS reserve + runtime + mutable state + scratch + staging + resident weights + safety margin must fit the measured effective budget. Disk cache has a separate quota. File-backed pages still consume RAM while resident. Track RSS, committed memory, page faults, GPU budget, storage throughput and allocation failures.

Example only: Mac 16 GB, Android 16 GB, Windows 8 GB RAM plus 4 GB discrete VRAM gives 40 GB physical system RAM across devices, not 40 GB usable model RAM. If measured contribution budgets are 11, 9 and 5 GB, the sum is 25 GB before any unaccounted shared overhead. A 35B model at an idealized 2 bits/parameter is 8.75 GB decimal before mixed tensors, quantisation metadata and runtime state. Use actual manifest sizes, not parameter-count estimates, for admission.

## 8. Platform strategy

| Platform | CPU | GPU | Memory and lifecycle |
|---|---|---|---|
| macOS | Existing ARM64/NEON paths | Metal | POSIX mmap, unified memory budget, pressure and thermal monitoring |
| Windows x86-64 | Existing MinGW/AVX2 build path | CUDA; Vulkan candidate | Windows file mapping compatibility, commit and VRAM budgets, service/CLI lifecycle |
| Android ARM64 | NDK Clang, portable C/NEON; dotprod/i8mm only when detected | Vulkan candidate; CPU fallback | Bionic/POSIX mapping, app-private cache, foreground lifecycle, thermal and battery limits |

Android is a port, not a rewrite. Start with NDK ARM64 CPU-only native worker and a tiny JNI or CLI harness; add APK UI and GPU after correctness. Audit POSIX assumptions, OpenMP runtime, compiler feature detection, page sizes (including 16 KiB), alignment, sockets, file offsets, dynamic loading and storage access. Do not reuse macOS Metal code on Android. Existing Vulkan code may be portable but requires shader feature, driver, memory-type and numerical tests on real hardware. No NPU assumption.

Android application should expose pairing, memory/storage limits, charging-only policy, thermal limits, stop/drain, live resource use and explicit consent. OS process termination is treated as abrupt node loss. Foreground service rules and permissions must be checked against target Android versions; no promise of indefinite background execution.

Windows: qualify native build, CPU feature detection, CUDA device capabilities, mapping, socket/TLS portability and process termination on the actual Dell. Existing build infrastructure is evidence of intent, not proof of full Flock compatibility.

Reference: [Android NDK guide](https://developer.android.com/ndk/guides), [Android Vulkan](https://developer.android.com/ndk/guides/graphics), [Windows file mapping](https://learn.microsoft.com/en-us/windows/win32/memory/file-mapping).

## 9. Membership, authentication and trust

Proposed CLI (syntax subject to existing CLI audit):

```sh
colibri serve MODEL --cluster-enabled
colibri cluster invite --expires 5m
colibri worker --join HOST:PORT --pair-code CODE
colibri cluster nodes
colibri cluster drain NODE_ID
colibri cluster revoke NODE_ID
```

Default cluster listener disabled. When enabled, bind to an explicitly configured LAN interface; no automatic public exposure. Pair via short-lived single-use secret and verified host certificate fingerprint (QR optional). Establish mutually authenticated TLS using device keys and revocable certificates. Separate worker and client identities, scopes and credentials. Store keys in OS-protected storage where possible. Discovery is not authorization. Rate-limit pairing and provisioning; reject replayed invitations, expired leases and incompatible protocol versions.

```mermaid
stateDiagram-v2
  [*] --> Unpaired
  Unpaired --> Authenticating
  Authenticating --> Qualifying
  Qualifying --> Ready
  Qualifying --> Quarantined
  Ready --> Active
  Active --> Draining
  Draining --> Ready
  Active --> Lost
  Ready --> Lost
  Lost --> Authenticating
  Active --> Revoked
  Quarantined --> Revoked
```

Workers are trusted to see assigned weights and activations, which may reveal sensitive information. TLS protects transit, not a compromised worker. No arbitrary remote shell or executable upload; allowlisted operations only. Enforce quotas, sandbox, cache deletion policy and revocation. Do not claim remote attestation or confidentiality from the worker. Model license must permit distribution to authorised devices.

## 10. Protocol and registry

Use persistent authenticated connections; separate control traffic from bulk provisioning and execution so a large transfer cannot block heartbeats. Transport choice is an implementation decision; prototype framed binary messages over TLS with bounded queues, then compare alternatives. JSON is suitable for control metadata, not large activation arrays.

| Message | Purpose |
|---|---|
| HELLO / CAPABILITIES | Version, node ID, backend/format/shape capabilities, resource budgets |
| QUALIFY / RESULT | Known-answer tests and measured performance |
| HEARTBEAT / LEASE | Liveness, pressure, thermal state, queue depth, epoch |
| PROVISION / READY | Manifest, missing chunks, verified local handles |
| EXECUTE / RESULT | Typed input, operation ID, epoch, output and timing |
| CANCEL / DRAIN | Stop new work and release safely |
| STATE_EXPORT / IMPORT | Versioned state transfer at committed boundary |
| RELEASE / REVOKE | Drop leases and authorization |

Registry records node ID, boot ID, connection generation, lease expiry, supported capabilities, measured costs, resource limits, cached component digests and placement epoch. Host uses monotonic time for lease expiry. Reconnect is a new connection generation; cached weights may be reused after verification but old work results cannot be accepted. Heartbeat intervals and failure thresholds configurable; distinguish transient latency from loss. Bound outstanding requests and memory on both sides.

## 11. Placement and observation

First enforce hard constraints: correct model and format, qualified operation, enough memory/scratch, valid lease, compatible state, user policy. Then rank feasible candidates by predicted critical-path latency, capacity and resilience. Do not equate core count with compute throughput.

For each remote group estimate `T = queue + page_in + upload_activation + RTT + compute + download_result + synchronization`. For concurrent groups, layer time is approximately the slowest group plus routing and reduction, not the sum of all group times. Include local overlap and GPU staging. Penalize migrations, thermal throttling and low-confidence estimates. Prefer existing local placement on ties. Offer capacity-first, latency-first and balanced policies; no silent change of model or quantisation.

Track per-layer/expert routing heat, actual kernel time, queue delay, bytes transferred, page faults, cache hit rate, prefill and decode latency, energy/thermal state and fallback frequency. Learn from observed workloads, not arbitrary fixed assignments. Use minimum dwell time, hysteresis, cooldown and bounded migration budget to prevent oscillation. Pre-provision hot replicas where measured benefit justifies memory cost. Keep local tier optimizations intact; remote placement extends their scope.

Illustrative network math: hidden width 2048 and FP16 means 4096 bytes per input vector; FP32 output is 8192 bytes per expert. At 5 ms RTT, 40 sequential remote boundaries cost at least 200 ms/token before compute or transfer, capping at 5 tok/s. At 1 ms the same bound is 25 tok/s. These are hypothetical, not measured Qwen dimensions or device performance. Benchmark contiguous layer groups as an alternative to scattered experts. Wi-Fi may increase capacity while reducing speed; wired/USB networking is worth measuring.

## 12. Dynamic membership and SHIFT

A node can join or leave while serving. Registration alone need not pause inference: qualify and stage weights in the background, then atomically activate a new placement at a safe boundary. Graceful leave drains outstanding work and exports state; abrupt loss invalidates its lease immediately and triggers recovery. Multiple concurrent membership events are coalesced by a single host SHIFT coordinator; never allow two independent placement commits.

```mermaid
sequenceDiagram
  participant C as Client agent
  participant H as Colibri host
  participant W as Worker
  participant N as Replacement node or host
  W--xH: Connection lost
  H->>H: Fence old epoch and freeze affected work
  H-->>C: SHIFT PAUSE
  H->>H: Restore last committed boundary
  H->>N: Provision missing components
  N-->>H: Verified ready
  H->>N: Restore state if required
  H->>H: Validate and publish new epoch
  H-->>C: SHIFT RESUME
  H-->>C: Continue token stream
```

Proposed client subscription: `GET /api/shift` via SSE (or negotiated WebSocket). Host broadcasts cluster lifecycle events to authorised connected agents; include affected request IDs or a global scope. Host enforces pause independently of client acknowledgement. Existing OpenAI-compatible inference streams remain valid; do not inject nonstandard chunks into them by default. Clients unaware of SHIFT may time out; document that limitation and provide request-status/reconnect extension for aware clients.

```json
{"event":"SHIFT","event_id":42,"shift_id":"s-17","status":"PAUSE","reason":"NODE_LOST","node_id":"android-01","old_epoch":17,"scope":"affected_requests","request_ids":["r-1"],"resumable":true}
```

```json
{"event":"SHIFT","event_id":43,"shift_id":"s-17","status":"RESUME","new_epoch":18,"request_ids":["r-1"],"resumable":true}
```

Events also include PROGRESS, SUSPENDED, FAILED and CANCELLED where applicable. Persist or retain a bounded event log; support Last-Event-ID and status snapshot when history expires. Authenticate subscriptions and filter session identifiers by ownership. Client agents suspend ordinary idle timeout during PAUSE but retain a separate bounded recovery deadline, allow cancellation and do not resubmit automatically. Brewer integration belongs in `ChatInferenceService` after auditing its streaming and timeout contract. Resume only after host readiness, not merely node connection.

```mermaid
stateDiagram-v2
  [*] --> Running
  Running --> ShiftPending
  ShiftPending --> Paused
  Paused --> Rebalancing
  Rebalancing --> Validating
  Validating --> Resuming
  Resuming --> Running
  Rebalancing --> Suspended: insufficient resources
  Suspended --> Rebalancing: resources available
  Validating --> Rebalancing: validation failed
  Paused --> Cancelled
  Suspended --> Cancelled
```

## 13. Transactional inference and state recovery

The host maintains committed token index, token history, model/template identity, sampler RNG and penalties, stop matcher, position, KV logical lengths, DeltaNet recurrent state and convolution ring (or recoverable checkpoint references). Include prefill progress, speculative/MTP accepted-token boundary, and any model-specific mutable state. A checkpoint must describe a consistent boundary across all components, not a collection of unrelated snapshots.

For each decode step: begin with committed state; execute operations into tentative state; validate all outputs; sample; atomically commit state, token and stream sequence; publish committed token. On failure discard tentative output, restore previous boundary, fence old epoch and retry. Never publish an uncommitted token. Network retries cannot guarantee exactly-once delivery; sequence IDs and client deduplication provide logical exactly-once consumption for aware clients. A lost HTTP connection requires explicit resumable extension; ordinary OpenAI clients do not automatically resume.

KV append can use logical length rollback when existing entries are immutable; ring-buffer overwrite requires undo or versioning. DeltaNet state is recurrent and must be snapshotted, replicated or reconstructed by replay. A remote-only state export after abrupt loss is impossible. Initial phase keeps all mutable state on host, offloading stateless experts only. Later remote state uses host checkpoints at bounded intervals plus deterministic replay of committed tokens; choose interval from measured memory and recovery cost. Do not re-sample previously committed tokens during replay. Restore sampler state at boundary. Prefill recovery may replay chunks; speculative decoding commits only accepted tokens. If bitwise equality across heterogeneous kernels is not achievable, explicitly qualify tolerance and token divergence policy before enabling migration.

```text
begin(step, epoch)
  execute all required components
  reject stale epoch / incomplete result / non-finite output
  prepare state and sampled token
  commit(step, state, token, stream_sequence)
  publish committed token
on failure:
  fence epoch; discard tentative state
  restore checkpoint; replay committed history if needed
  replan; validate; retry uncommitted step
```

## 14. Host fallback and failure matrix

```mermaid
flowchart TD
  L[Node lost] --> A{Surviving qualified capacity?}
  A -->|Yes| B[Reassign components]
  A -->|No| C{Host resident capacity?}
  C -->|Yes| D[Host resident execution]
  C -->|No| E{Host paged execution feasible?}
  E -->|Yes| F[Host SSD-backed execution]
  E -->|No| G[Suspend and await resources]
  B --> H[Validate and restore]
  D --> H
  F --> H
  H --> I[Resume committed session]
  G --> A
```

| Failure | Required behaviour |
|---|---|
| Graceful drain | Stop assigning new work, finish or cancel leased work, migrate state, release |
| Abrupt disconnect | Fence epoch, discard late results, restore and reassign from canonical store |
| Worker OOM / thermal limit | Reduce admission, drain or replan; never silently truncate tensors |
| Corrupt cache / unsupported kernel | Quarantine capability, reprovision or use qualified alternative |
| Network partition | Host remains authority; workers expire leases and stop work |
| No worker remains | Host-only resident or paged fallback if feasible; otherwise suspend |
| Host disk full / model unavailable | Explicit failure or suspension; no fabricated weights |
| Host crash | Out of scope for initial live SHIFT guarantee; durable session recovery is separate phase |
| Client disconnect | Preserve bounded session state per policy; reconnect by authenticated request ID if supported |
| Repeated shift failure | Bounded retries/backoff, expose reason, allow cancellation |

No automatic model downgrade, context truncation or quantisation substitution. Host-only feasibility must be evaluated before admitting a model if guaranteed fallback is requested. A model larger than host storage or minimum working set cannot be guaranteed to resume without workers.

## 15. Implementation phases and dependency gates

| Phase | Work | Exit evidence |
|---|---|---|
| P0 audit | Map actual serve, model, tier, state, kernel and platform paths; baseline standalone | Pinned commit, call graph, format inventory, reproducible tests and timings |
| P1 abstraction | Local component execution contract and capability registry; no network | Existing standalone outputs and performance preserved; no duplicate model logic |
| P2 transport | Authenticated worker, leases, framing, quotas, known-answer remote operation | Two processes, real remote math, rejected invalid credentials and malformed requests |
| P3 residency | Content-addressed provisioning, disk mapping, budgets, eviction | Transfer once, reconnect cache reuse, bounded memory, hash mismatch rejection |
| P4 MoE | Remote stateless expert batches, host router/reduction, prefill/decode | Real two-device inference, output comparison, per-operation telemetry |
| P5 SHIFT | Dynamic join/drain/loss, epoch fencing, host fallback, client events | Kill worker mid-token; resume without missing/duplicate committed tokens |
| P6 Windows/Android | Windows qualification in parallel from P2; Android NDK CPU then Vulkan | Real devices, capability matrix, thermal/memory and lifecycle tests |
| P7 stateful components | DeltaNet/attention state migration, checkpoint/replay, layer groups | Fault injection at every mutation boundary, state and token equivalence |
| P8 adaptive placement | Heat, cost model, replicas, topology learning | Controlled A/B evidence, no thrashing, policy constraints respected |
| P9 product hardening | Security review, long-run tests, client integration, packaging | Documented compatibility, operational limits, reproducible acceptance report |

P0 -> P1 -> P2 -> P3 -> P4 -> P5. Platform qualification can run in parallel after P1/P2 contracts stabilize. P7 requires P5 and explicit state recovery qualification. P8 requires measured P4/P5 data; P9 requires all advertised features qualified. Do not implement the entire architecture in one patch.

## 16. Mandatory experimental qualification

Before any long run, execute a lightweight end-to-end gate. Verify actual binary/build digest, effective configuration, model hash, worker identity, selected kernel and quantisation, instrumentation activation, placement epoch, cache state, expected output, telemetry schema, result isolation and automatic teardown/restoration. Configuration acknowledgement alone is not evidence of execution. Use known-answer math and independent observation. Abort before extended experiments if any gate fails.

Test matrix: scalar oracle vs local backend vs remote backend; IQ2_XXS and other formats individually; single/batched expert; prefill/decode; warm/cold cache; host-only vs distributed; graceful join/leave; kill during upload, expert compute, result collection, state mutation, sampling and stream publication; duplicate/late results; reconnect with old epoch; malformed frames; memory pressure; slow worker; simultaneous loss; cancellation during SHIFT; client SSE reconnect; Android process death; Windows GPU allocation failure. Include multi-session isolation and long context tests.

Numerical acceptance: exact identity of tensor metadata and expert IDs; finite outputs; per-format predeclared absolute/relative tolerances against reference; deterministic token equality for qualified strict mode where feasible; report divergence rather than hiding it. Use fixed seeds, prompts, sampling parameters, model and build hashes. No fabricated benchmark values.

Performance acceptance: report TTFT, prefill tok/s, decode tok/s, p50/p95/p99 step latency, remote RTT, bytes/token, compute/queue/page-in time, peak RAM/VRAM, energy/thermal behaviour, provisioning time and SHIFT recovery time. Compare standalone, local adapter, loopback worker, LAN worker and mixed topology. Suggested initial standalone regression gate <= 5% median decode overhead with cluster disabled, subject to baseline variance and user approval. No mandatory speedup claim; demonstrate a capacity benefit or measured performance benefit for each recommended topology.

## 17. Security and operational invariants

1. Host is sole model and topology authority; workers cannot change sampling or routing.
2. Every accepted operation belongs to current epoch, valid lease and authenticated session.
3. All selected experts contribute exactly once to canonical reduction; no partial result is committed.
4. Immutable weight identity survives migration; state identity includes session and committed step.
5. No worker is sole source of canonical weights or unrecoverable committed state in supported recovery mode.
6. Resource budgets are enforced locally and centrally; no hidden overcommit.
7. Cluster disabled means no worker listener and no regression of existing API semantics.
8. No automatic execution of untrusted code, silent model substitution or unqualified kernel fallback.
9. Clients receive explicit pause/resume/failure status; host recovery does not depend on client ACK.
10. Observations and tests, not advertised capability, authorize production placement.

## 18. Open decisions and first practical milestone

Decisions proposed without implementation evidence: single host authority; SSE SHIFT subscription; TLS framing prototype; host-owned mutable state for v1; content-addressed cache; strict numerical mode; safe suspension when fallback impossible. Confirm exact CLI and API conventions, transport library, certificate lifecycle, cache format, checkpoint interval, recovery deadlines and acceptable numerical tolerances after P0. Verify Windows runtime on actual hardware and Android NDK/Vulkan support before claiming compatibility. No repository code changes are required to accept this design.

First milestone: run the same quantised MoE expert on Mac and a Windows worker, provision its weights once, compare output against a local oracle, measure RTT and compute separately, then kill the worker during a real decode step and recover on the Mac. Android CPU worker follows the same contract. The success criterion is not a spectacular tokens-per-second number; it is correct, observable, recoverable execution across a changing physical topology.

**Colibri Flock is one logical inference machine assembled from independently authorised physical resources.**
