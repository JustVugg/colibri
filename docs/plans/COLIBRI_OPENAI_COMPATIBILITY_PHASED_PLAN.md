# Colibri OpenAI Compatibility: Phased Implementation Plan

**Status:** proposed; research and planning only (2026-11-30)
**Scope:** OpenAI Chat Completions compatibility first, without destabilising Colibri's native engines, CLI, existing HTTP users, or non-OpenAI endpoints.
**Non-goal of this document:** implementing the adapter or changing inference behavior.

## 1. Executive decision

Colibri should make `c/openai_server.py` a protocol boundary, rather than let its request object become the engine's configuration model. The target path is:

```text
OpenAI client / raw HTTP
          |
OpenAI Compatibility Adapter
  parse -> validate -> normalize -> capabilities -> serialize
          |
Colibri Native Inference Contract
  effective configuration + provenance + explicit capability set
          |
native prompt renderer / tokenizer / logit pipeline / engine / backends
```

The adapter owns OpenAI request semantics and error contracts. Native code owns prompt rendering, tokenization, logits, sampling, token budgets, stopping, reasoning execution, KV state, and execution backends. A new capability must be implemented once in the native contract and then reused by CLI, Python-facing paths, this adapter, and future adapters. The adapter must not emulate sampling, penalties, constrained decoding, or thinking budgets in Python.

The implementation sequence deliberately separates contract extraction from native feature work. It prevents a second, incompatible sampling implementation in `openai_server.py`, preserves the current working CPU/quantized paths, and makes every inference-affecting requested field either applied and observable or explicitly rejected. It does **not** promise that every field in today's OpenAI surface is meaningful for every locally loaded model.

## 2. Evidence baseline and audit conclusions

### 2.1 Repository architecture observed

| Layer | Current evidence | Implication |
|---|---|---|
| HTTP/API | `c/openai_server.py`: `APIHandler.do_POST` dispatches Chat Completions, legacy Completions, embeddings, images, Anthropic Messages, and SystemOne. `APIHandler.chat_completion` renders before calling `generation`. | Extract the OpenAI adapter incrementally inside `c/` first; do not rewrite all endpoints together. |
| Existing normalization | `generation_options()` validates `n`, `best_of`, penalties, `logit_bias`, response formats, budgets, temperature, top-p, stop sequences, and tool choice. | It is the most natural evidence source for the initial adapter normalization tests, but it mixes protocol policy with gateway wiring and must not become the native contract. |
| Rendering and model variation | `render_chat_for_arch()` dispatches to family/template renderers. Current code has specific handling for GLM, Qwen, DeepSeek, Kimi, MiMo, LFM, Muse, and others. | Template choice and reasoning support are model capabilities, not universal OpenAI semantics. Preserve renderer-specific golden tests. |
| Engine boundary | `Engine.generate()` serializes one request to the engine. The native service codecs carry `max_tokens`, `temperature`, and `top_p` (`c/serve_codec.h`, `c/decode_batch.h`). | Version this wire/native request shape deliberately; do not scatter extra command fields into individual engine launchers. |
| Sampling | `c/qwen36_sample.h:serve_sample()` provides temperature + top-p only; `c/qwen36.c:serve_one_turn()` calls it for each generated token. | Top-k, penalties, logit bias, deterministic request seeding, and min-p need a unified native logit-processing/sampling design—not adapter simulation. |
| Responses and streaming | The gateway already emits OpenAI-shaped JSON/SSE, stop filtering, usage, logprobs for supported engines, tool-call parsing, and timing metadata. | Keep those working paths while putting response construction behind a serializable compatibility response model. |
| Existing contract documentation | `docs/api.md` documents intentional extensions and limitations; `docs/api-reference/openapi.json` is a Colibri-local OpenAPI 3.1 description. | The local schema must be generated or verified against adapter behavior; it cannot be treated as proof of OpenAI conformance. |
| Existing tests | `c/tests/test_openai_server.py`, `test_openai_tools*_e2e.py`, per-family chat-template tests, context/stop/thinking tests, and serving benchmarks exist. | Extend these in layers; retain every current family regression suite as a compatibility gate. |

### 2.2 Preliminary Brewer findings, independently classified

| Item | Verified current behavior | Classification | Required outcome |
|---|---|---|---|
| `temperature` | Top-level number is validated in [0, 2], defaulting to `COLI_TEMP` or 0.7, and sent through the engine interface. | Fully supported for engines consuming the standard service fields. | Retain; move default/provenance resolution into the native contract. |
| `top_p` | Top-level number is validated in (0, 1], defaults to 0.9, and reaches the engine sampler. | Fully supported for engines consuming the standard service fields. | Retain and document effective default per model/server. |
| `top_k` | Not a core Chat Completions parameter; native sampler has no top-k stage. Anthropic currently rejects it. A nested `chat_template_kwargs.top_k` is not read. | Missing native **local extension**, not an OpenAI-core defect. | Design native top-k, expose only through the extension namespace after Phase 4. |
| `frequency_penalty`, `presence_penalty` | Any truthy/non-zero value is rejected by `generation_options()`. | Explicitly rejected OpenAI-core parameter; missing native capability. | Implement only after native history semantics and logit pipeline are accepted. |
| `max_completion_tokens` | Accepted, aliases legacy `max_tokens`, and is clamped to the server cap. | Partially supported: budget is applied but total/reasoning accounting must be qualified per engine. | Define one budget ledger and visible/reasoning accounting. |
| `chat_template_kwargs` | No OpenAI-core field and no current consumption by Colibri. | Unsupported third-party/local extension; client nesting is not evidence that core controls were ignored. | Define a namespaced extension policy; never promote arbitrary nested values. |
| `chat_template` | No current top-level behavior in the reviewed Chat Completions path. | Non-standard extension; potentially unsafe because it changes prompt semantics. | Do not accept arbitrary client templates in the initial milestone; use server-selected, model-owned templates. |
| `enable_thinking` | Top-level extension is consumed; the server also maps `reasoning_effort` and applies model/template guards and defaults. | Model-dependent Colibri extension. | Keep separate from OpenAI core; expose effective mode/capability, not a claim of universal reasoning support. |
| `max_thinking_tokens` | Not found in the adapter/native service request. | Missing local capability/extension, not a core Chat Completions field. | Design native sub-budget only after exact reasoning boundary semantics are model-qualified. |
| `reasoning_effort` | Validated against Colibri's set and passed to renderers; it can enable reasoning and influence model prompts/templates. | Partially supported and model-dependent. | Define per-model capability levels and distinguish prompt policy from hard token enforcement. |
| `seed` | Accepted but silently discarded; no per-request native seed is sent. | Incorrectly implemented for a field represented as compatible; no deterministic guarantee. | Either implement deterministic request-scoped RNG or reject with a clear unsupported error until it exists. |
| `logit_bias` | Empty/null accepted; non-empty rejected. | Explicitly rejected OpenAI-core parameter; missing native capability. | Implement as native logit transform with tokenizer/model capability checks. |

Important: moving a sampling or budget field from `chat_template_kwargs` to the top-level request would repair a client request-construction error only if that field is actually a supported Colibri top-level field. It must not cause the adapter to rummage through third-party template kwargs or silently reinterpret them.

### 2.3 Compatibility classifications and initial matrix

This is a planning baseline, not a marketing support claim. “Runtime qualified” means a scripted real-engine test is still required before certification.

| Surface | Status | Current behavior / gap | Priority |
|---|---|---|---|
| `POST /v1/chat/completions` basic text, model check, messages | Partially supported | Persistent server, model validation, text roles, JSON/SSE exist; content-part parity is model-dependent. | P0/P2 |
| system/developer/user/assistant/tool roles | Partially supported | Renderers accept variants but semantics and all content shapes differ by template. | P0/P6 |
| `temperature`, `top_p` | Fully supported pending runtime qualification | Validated and propagated through current standard engine wire fields. | P0/P1 |
| `max_completion_tokens` / `max_tokens` | Partially supported | Applied cap/clamp; need unambiguous accounting and conflict policy. | P1/P5 |
| `stop` | Partially supported | Up to current gateway limits, removal and stream filtering exist; token/byte boundary and reasoning-model policy need tests. | P0/P5 |
| `n` | Explicitly rejected except 1 | `n != 1` returns 400. | Deferred: document, then decide native multi-choice scope. |
| `frequency_penalty`, `presence_penalty` | Explicitly rejected | Native sampler has no token-history transforms. | P4 |
| `logit_bias` | Explicitly rejected | Non-empty mapping rejected. | P4 |
| `seed` | Incorrectly implemented | Accepted but ignored. | P1/P4 |
| `logprobs`, `top_logprobs` | Model-dependent | Gateway validation and some engine channels exist; other engines reject. | P0/P2 |
| `response_format` JSON object/schema | Partially supported | Grammar handling exists but comments indicate some paths are draft acceleration rather than a hard output constraint. | P0/P7 |
| tools/tool choice/tool history | Partially supported | Several model renderers/parsers; strict mode limited; parallel semantics unqualified. | P0/P7 |
| parallel tool calls | Model-dependent | Client field may be accepted/ignored; actual output depends on renderer/model. | P2/P7 |
| streaming and `[DONE]` termination | Partially supported | Existing SSE paths are substantial; run event-schema and cancellation conformance harness. | P0/P7 |
| usage and reasoning-token usage | Partially supported | Prompt/completion fields exist; reasoning boundaries/token counts are not uniformly native. | P3/P5 |
| error object/status | Partially supported | `APIError` maps structured failures; audit schema/type/param/code/status consistency. | P0/P2 |
| `GET /v1/models`, `/v1/models/{id}` | Partially supported | One loaded model is exposed. Validate official object shape and capabilities extension. | P0/P2 |
| `POST /v1/embeddings` | Model-dependent | Available only when engine advertises embeddings. | P0, separately from chat milestone |
| legacy `POST /v1/completions` | Partially supported | Retain separately; token-ID prompt extension is engine-specific. | P2 after Chat Completions core |
| image/audio and Responses API | Not applicable to initial milestone | Existing image endpoints are distinct; multimodal inputs are not blanket chat compatibility. | Deferred with explicit scope |

## 3. Protocol and extension policy

### 3.1 Sources of truth

The OpenAI OpenAPI repository is the machine-readable source of request/response schemas. The current official Chat Completions reference is the human-readable semantic reference. It explicitly says model support varies, particularly for reasoning models; therefore this plan treats an official field as a protocol request shape, not a guarantee that every local model can execute it. The official Python and Java SDKs are compatibility clients and test fixtures, not alternative specifications.

Comparative engines are implementation references only. vLLM uses request extra bodies for non-OpenAI fields including `top_k`, and exposes `chat_template_kwargs` as a renderer-specific feature. Hugging Face similarly treats template keyword arguments as renderer variables and documents sampling processors separately. Those examples support a strict separation between standard protocol fields, model/template capabilities, and local extension fields; they do not make those extensions OpenAI fields. llama.cpp is useful comparison evidence for server capability reporting and constrained output, but does not define Colibri's contract.

### 3.2 Request namespaces and unknown-field policy

1. **OpenAI core:** accepted only when the official specification and Colibri's declared per-model capability both allow it. Validate type/range and return structured 4xx errors for unsupported capabilities.
2. **Colibri extensions:** use one explicit object, proposed as `colibri: { ... }`, or a documented `x_colibri_*` field family for backwards compatibility. Never use a generic third-party object as an implicit parameter tunnel. The exact spelling is a P0 decision and must reserve collision-free names.
3. **Template controls:** `colibri.template` may select a server-registered template only; raw client-provided template source is out of scope for this milestone. `colibri.template_args` is allow-listed per registered template and is never recursively merged into request generation settings.
4. **Compatibility modes:** `strict` rejects unknown/unsupported inference-affecting fields. `legacy` accepts only explicitly enumerated historic aliases and returns deprecation diagnostics. Neither mode may silently ignore an inference-affecting setting.
5. **Conflicts:** core and extension aliases for the same semantic option must either be equal after normalization or fail with `invalid_request_error` identifying both fields. No “last key wins.”
6. **No-op hosted bookkeeping:** fields that Colibri deliberately cannot apply (for example `store`) may be accepted only if documented as non-inference-affecting no-ops, recorded in diagnostics, and excluded from a strict behavior certification claim.

### 3.3 Local-inference interoperability aliases

The OpenAI protocol does not define local sampler/template controls, but the official OpenAI SDKs permit client-specific fields to be carried in a raw body or `extra_body`. vLLM documents this pattern for `top_k`, `min_p`, `repetition_penalty`, and `chat_template_kwargs`; llama.cpp documents equivalent request/server controls including `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, `seed`, frequency/presence penalties, grammar, and a configurable sampler order. They are comparative interoperation targets, not additions to the OpenAI contract. [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/), [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

P0 must define and pin an alias registry with the following provisional posture:

| External spelling | Normalized Colibri field | Availability and conflict rule |
|---|---|---|
| `top_k` | `colibri.sampling.top_k` | Accept only after P4-02 has a native capability. A direct body key is a vLLM/llama.cpp interoperability alias; reject before then. |
| `min_p` | `colibri.sampling.min_p` | Same rule as `top_k`. |
| `repetition_penalty` | `colibri.sampling.repetition_penalty` | vLLM-compatible alias; available only after P4-03. |
| `repeat_penalty` | `colibri.sampling.repetition_penalty` | llama.cpp-compatible alias; must equal `repetition_penalty`/native field when more than one is supplied. |
| `repeat_last_n` | `colibri.sampling.penalty_history_tokens` | llama.cpp compatibility alias only after the native history window has specified semantics. It must not silently change the OpenAI frequency/presence scope. |
| `chat_template_kwargs` | `colibri.template_args` | vLLM-compatible container only for an allow-listed, model-template capability set. It can never carry sampling/budget controls or raw template source. |
| `enable_thinking`, `max_thinking_tokens` | `colibri.reasoning.*` | Retain documented Colibri extension aliases only after model capability validation; they are not OpenAI-core fields. |
| `seed` | `colibri.sampling.seed` | Core-field spelling is normalized only when P4-04 makes it effective; otherwise reject, never ignore. |

Aliases are selected by a documented server compatibility profile (`native`, `vllm`, `llama_cpp`, or an explicit allow-list) and always appear in provenance as `compatibility_alias`. In strict mode they require that profile or the native namespace; in legacy/interoperability mode they may be accepted directly for drop-in clients. Any semantic conflict, unknown nested template key, unsupported model capability, or unavailable native transform is a named 4xx. No profile may redefine official OpenAI fields or cause a third-party default (for example a sampler order or model `generation_config`) to override an explicitly supplied Colibri/OpenAI value.

### 3.4 Proposed native contract (conceptual, not an implementation API)

```text
NativeGenerationRequest
  prompt: RenderedPrompt | StructuredConversation
  model: ModelIdentity
  limits: { completion_tokens, context_tokens, reasoning_tokens? }
  sampling: { temperature, top_p, top_k?, min_p?, seed?, transforms[] }
  stops: { token_sequences?, byte_sequences?, eos_policy }
  output: { stream, logprobs?, constrained_output?, tool_protocol? }
  reasoning: { mode, effort?, budget? }
  cache: { slot, reuse_policy }
  provenance: field -> { source, normalized_from, default_source }
```

The native request is immutable after resolution. A separate `EffectiveGenerationConfig` must record the final resolved values, capability decisions, clamp actions, and rejected options. It must not retain raw prompt/message text by default.

## 4. Native inference design decisions to prove before implementation

### 4.1 Unified logit-processing pipeline

Use ordered transforms over raw per-step logits, then sample once. Proposed order, to be validated against the chosen model/tokenizer semantics:

1. finite-logit guard and native forbidden/EOS policy;
2. logit bias by native token ID;
3. presence/frequency/repetition transforms using an explicit generation-history scope;
4. grammar/schema mask or other hard constraints;
5. temperature (or greedy path for zero temperature);
6. truncation filters in a documented order: top-k, top-p, min-p;
7. normalized draw from a request-scoped RNG.

Do not conflate the transforms. Frequency penalty subtracts a coefficient multiplied by occurrence count; presence penalty subtracts a coefficient once if the token occurred; repetition penalty is a sign-sensitive multiplicative/divisive transform in common local-engine conventions and is therefore an extension with its own semantics. All must specify whether history includes prompt tokens, generated reasoning tokens, generated tool syntax, and hidden template control tokens. The initial default should be a clearly named, native token history—not decoded text—because byte/text matching is tokenizer-dependent.

Maintain an O(1) or amortized-O(1) token-count table sized to the active vocabulary, preferably with generation/request stamps to avoid clearing a vocabulary-sized array per request. Keep a compact generated-token sequence where ordered constraints require it. Benchmark each added transform against the current sampler at representative vocabulary sizes and CPU/Metal/CUDA/Vulkan configurations.

### 4.2 Determinism

Replace process-global `rand()` dependence with a request-scoped, explicitly seeded PRNG whose algorithm and seed derivation are testable. `seed` is meaningful only for a fixed model artifact, tokenizer/template, native configuration, execution ordering, and deterministic backend path; response metadata must say that it is best-effort rather than promise cross-device bit identity. Until request seeding exists, a supplied `seed` must be rejected, not accepted and discarded.

### 4.3 Budgets, stopping, and reasoning

The engine should count generated native tokens before presentation transforms. `max_completion_tokens` must include all tokens Colibri defines as completion work, including reasoning tokens where an engine can identify them. `max_thinking_tokens` is a Colibri extension and needs model-specific boundary detection before it can be enabled. Stop sequences need a specified matching representation: byte-stream compatibility filtering can remain an output safeguard, but native completion accounting and hard stop behavior require token/decoder-aware treatment and tests for split UTF-8 and split stop strings.

### 4.4 Structured output and tools

`response_format: json_schema` must mean a verified output constraint, not only a speculative-draft hint. If an engine cannot enforce the schema, reject the strict request or advertise a clearly non-conformant best-effort extension—never return a normal success as though strict schema output had been enforced. Tool-call parsing remains a model/template capability; parallel calls require output/parser evidence, not merely accepting `parallel_tool_calls`.

## 5. Observability and experiment qualification

### 5.1 Effective configuration record

Phase 0 establishes the first executable version of this evidence path against the *current* gateway and engine before any adapter refactor. It must capture a decoded engine command plus a separate observed execution effect; an engine ACK is only corroborating evidence. Phase 3 turns that initial runner/record into the durable, authenticated product-facing telemetry design.

Add a redacted, structured record with these stages:

```text
received request fields
  -> adapter-normalized core + extension fields
  -> capability and conflict decisions
  -> defaults and clamps
  -> native request
  -> engine-accepted/effective configuration
  -> rendered-template fingerprint and token counts
  -> generation/termination/accounting outcome
```

Expose it through one authenticated debug/telemetry interface (for example a request-ID lookup or opt-in response header), not by adding non-standard fields to ordinary OpenAI JSON. Include configuration provenance, model/template fingerprint, backend, token counts, effective sampling parameters, rejected/ignored non-inference metadata, cache reuse state, and stop/finish cause. Hash or size-only represent prompt/template data unless an explicit secure local debugging option is enabled. Do not log credentials or full sensitive messages.

### 5.2 Mandatory experiment qualification gate

Every prolonged compatibility, behavior, or performance run must first produce machine-readable assertions for:

- executable/build revision, model artifact and quantization fingerprint;
- actual engine family, backend selection, and native capability set;
- adapter-to-native parameter propagation for the field under test;
- enabled instrumentation and expected telemetry field presence;
- cache isolation/state, service PID/port ownership, resource headroom, and restoration plan;
- fixed prompt/test corpus checksum and deterministic request setup where possible;
- test result directory and schema version.

If any assertion fails, mark the run `not_qualified` and stop before collecting performance or behavioral conclusions. Compilation, an HTTP 200, or a Metal kernel smoke test is not qualification evidence for actual inference dispatch or configuration application.

## 6. Phased roadmap

Each item begins at **Not started**. “Completion evidence” means files, command output, test IDs, or telemetry artifacts committed/recorded by the implementing change—not an assertion in a PR description.

### Work-item contract (inherited by every P-item below)

The short entries below define their unique delta. Each P-item also has the following explicit, non-optional fields; the implementation issue/checklist for that ID must fill its concrete values before coding begins:

| Required field | Per-item rule |
|---|---|
| Status, objective, background | Status is **Not started**; the heading and Objective state the deliverable. Background is the applicable evidence row in §2 plus the phase entry gate. |
| Current implementation evidence | The cited symbols/files in the item and §2.1 are the baseline. P0-03 must extend this to a line/function-level source map before later phases alter it. |
| Prerequisites/dependencies | The phase entry gate and explicit `Dependencies` line are hard prerequisites; an unmet gate blocks the item rather than being waived. |
| References | §7 applies to every adapter/protocol item; the OpenAI reference/OpenAPI are authoritative for core semantics, while vLLM, llama.cpp and Hugging Face are comparative only. The exact pinned revision/section must be recorded in the item evidence. |
| Affected source/test/docs | Every change lists exact production files, tests, docs, capability-ledger rows and wire-protocol versions before edit. Absence of an intended production change is recorded as `docs/tests only`. |
| Architectural approach and steps | The item's Approach is the implementation outline. It must be expanded into small reversible commits that preserve the §1 ownership boundary and do not duplicate a native algorithm in the adapter. |
| Mathematical considerations | For sampling, penalties, RNG, budgets, logprobs or constraints, include equations/order/history scope and a small oracle. For non-mathematical items record `not applicable` and why. |
| Invariants/failures/regression risks | Preserve valid existing CLI/Python/HTTP behavior, CPU fallback, model files, quantized paths, template goldens, and explicit-error behavior. Enumerate each changed default, wire field, response/event, cache, concurrency, sensitive-data, and backend-dispatch risk. |
| Tests and machine-verifiable acceptance | Add unit/contract/runtime tests with stable IDs; run qualified real-engine tests where behavior needs engine proof. Acceptance must name artifacts and assertions, not vague success text. |
| Performance implications | Measure against P0 baseline for every hot-path or serialization change; otherwise record a zero-hot-path rationale and run an adapter-overhead check. Thresholds are derived from P0, never assumed. |
| Rollback | Every code item has a scoped feature flag, compatible shim, or commit-level revert plan; every protocol/doc change has a compatibility/migration note. Data/model/cache destructive rollback is prohibited. |
| Deliverables/completion evidence | Deliver code/tests/schema/docs/fixture/telemetry artifacts appropriate to the item, plus command output and qualified manifest. Attach changed compatibility-matrix rows and a final status only after all acceptance assertions pass. |

An item cannot be marked complete while any inherited field is unresolved. This makes the roadmap executable without silently losing the operational detail that a compact phase description would otherwise omit.

### Validated dependency graph and parallel tracks

The dependency graph is a DAG. A phase number indicates delivery grouping, not a global serial barrier. The implementation scheduler must use these explicit edges instead:

```text
P0-01 -> P0-02, P0-03, P0-04
P0-03 -> P0-04 -> P1-01, P1-04, P3-01, P3-03, P9-01
P1-01 -> P1-02 -> P1-03, P2-01, P5-01
P2-01 -> P2-02, P2-03, P6-01
P3-01 -> P3-02; P0-04 -> P3-01
P1-02 + P3-01 -> P4-01 -> P4-02/P4-03/P4-04
P1-02 + P3-01 -> P5-01 -> P5-02/P5-03
P1-04 + P2-01 -> P6-01 -> P6-02
P2-03 + P5-01 -> P7-03; P2-01 + P6-01 -> P7-01; P4 + P6 -> P7-02
P7 + P3 -> P8 -> P9 -> P10
P10 -> P11 (optional; after applicable core qualification)
```

This removes the former forward edge from P5-02 to Phase 6: P1-04 provides the minimum model/template capability inventory before budgets/reasoning work begins, and P6 later enriches it. It also allows P5 (budgets, reasoning, stop policy) to proceed after the configuration/observability foundations, in parallel with P4 sampling transforms. P5 waits only for a specific feature when it actually needs that feature (for example constrained-output precedence may wait for P7), not for all sampler work.

### Phase 0 — Research, inventory, and compatibility contract

**Entry gate:** cleanly capture the current branch/revision and preserve unrelated worktree changes.
**Exit gate:** versioned compatibility matrix, source map, reference ledger, minimum executable qualification harness, and execution-effect baseline suite exist; no implementation behavior has changed.

#### P0-01 — Freeze an authoritative compatibility ledger

- **Objective:** Convert this baseline matrix into a machine-readable and human-readable inventory for Chat Completions, models, embeddings, legacy completions, and separately scoped endpoints.
- **Evidence / affected files:** `c/openai_server.py`, `docs/api.md`, `docs/api-reference/openapi.json`, `c/tests/test_openai_server.py`; add planning/test artifacts only.
- **Approach:** enumerate every official field/schema/event/error used by supported official SDK versions; record type, range, default, model applicability, runtime status, source function, classification, owner phase, risk, and test ID.
- **Invariants/failures:** no field is marked supported solely because it parses; omitted, null, invalid, conflicting, unsupported, and model-inapplicable values are separate cases.
- **Tests/acceptance:** validator rejects stale/missing status/reference/source cells; review samples compare ledger rows to live handler behavior. **Deliverable:** `docs/api-reference/compatibility-matrix.*`. **Rollback:** documentation-only removal. **Dependencies:** none.

#### P0-02 — Capture reference snapshots and SDK contract fixtures

- **Objective:** Pin the exact OpenAI OpenAPI revision and official Python/Java SDK revisions used for conformance tests.
- **References:** OpenAI OpenAPI repository; official Chat Completions reference; `openai-python`; `openai-java` (full ledger in §7).
- **Approach:** store revision/URL/date/license metadata and derive a narrow Chat Completions fixture set; never vendor an unreviewed generated SDK schema into the runtime.
- **Acceptance:** an automated job reports diff against the pinned specification and flags changed covered fields. **Risk:** spec drift. **Rollback:** retain prior pin and regenerate fixtures. **Dependencies:** P0-01.

#### P0-03 — Trace the request lifecycle and establish source ownership

- **Objective:** Produce a call graph from HTTP body to renderer, `Engine.generate`, native command/codec, sampler, response and SSE termination.
- **Evidence:** `APIHandler.chat_completion`, `generation_options`, `render_chat_for_arch`, `Engine.generate`, `serve_codec.h`, `decode_batch.h`, `qwen36_sample.h`, `qwen36.c`.
- **Approach:** identify per-engine deviations, current global state, and all locations applying defaults or mutable policy.
- **Acceptance:** every compatibility matrix row names one authoritative current owner and planned owner; duplicate/default conflicts are listed. **Deliverable:** source-map section in the ledger. **Dependencies:** P0-01.

#### P0-04 — Minimum executable qualification and execution-effect baseline

- **Objective:** Establish the smallest runnable, machine-verifiable qualification harness *before* any adapter or native-contract refactor, and use it to prove actual execution rather than request parsing or engine acknowledgement.
- **Approach:** create a test-only harness/manifest schema that records executable/build revision, model/quantization fingerprint, selected backend and runtime markers, request bytes, gateway-to-engine command/codec evidence, cache state, instrumentation availability, and cleanup/restoration result. For each existing control under test, require two independent signals: (1) the engine-side accepted/decoded value and (2) an execution/mathematical effect. Examples: temperature/top-p use a fixed-logit oracle or deterministic engine probe; token budget uses native generated-token count and `length` termination; stop uses decoded-output/termination evidence; reasoning uses rendered template plus measured native token/marker evidence. An ACK alone is explicitly insufficient.
- **Failure handling:** where the current engine cannot expose an applied value or a safe effect probe, mark that control `unverified`, retain its current compatibility classification, and block any claim that it is fully supported. Do not add production instrumentation in this planning phase; identify the minimum later instrumentation required in P3-01/P3-02.
- **Acceptance:** baseline artifacts contain model/quantization/backend hashes, raw request and normalized command fingerprints, observed engine/runtime markers, effect-oracle result, TTFT/prefill/decode/RSS/cache/queue measurements, and a passing qualification manifest. At least one representative CPU path and every safely available backend/model family are independently classified `verified`, `unverified`, or `not applicable`; no cross-machine numbers are conflated. **Deliverable:** versioned `qualification-manifest` schema, runner, effect-oracle fixtures, and evidence index. **Rollback:** test/docs-only removal. **Dependencies:** P0-03.

### Phase 1 — Native inference configuration contract

**Entry gate:** P0 ledger and source map accepted.
**Exit gate:** one immutable native request/effective-config representation is used by the existing gateway without changing declared behavior, and every default has provenance.

#### P1-01 — Define native request, capability, and provenance types

- **Objective:** Introduce the authoritative native configuration contract behind the current engine interface.
- **Approach:** define typed/versioned configuration, capability descriptors, source/provenance enums, and validation errors in a narrowly scoped shared module/header; adapt existing gateway values into it without altering engine algorithms.
- **Invariants:** no OpenAI types leak into native sampler/engine structures; no raw prompt logging; contract can represent “unsupported” distinctly from default/null.
- **Tests:** construction, immutability, serialization/redaction, and backward-equivalence tests for existing temp/top-p/max/stop requests.
- **Acceptance:** each existing engine receives values equivalent to baseline traces; static check prevents direct legacy option construction in migrated paths. **Risk:** default drift. **Rollback:** feature flag/adapter shim returning to legacy construction. **Dependencies:** P0-03/04.

#### P1-02 — Centralize default, clamp, and conflict resolution

- **Objective:** Resolve all values exactly once with source precedence: explicit request > valid documented compatibility alias > server policy > model default > native default.
- **Approach:** encode clamp/reject decisions as data; resolve `max_completion_tokens`/`max_tokens` conflict explicitly; distinguish server ceilings from model context limits.
- **Acceptance:** table-driven tests cover omission, null, invalid values, equal/conflicting aliases, operator defaults and model defaults; effective-config trace reports the source of every applied value. **Dependencies:** P1-01.

#### P1-03 — Correct seed semantics before claiming support

- **Objective:** Stop accepting ineffective `seed` values.
- **Approach:** first change behavior only under a documented compatibility decision: reject `seed` until P4 native RNG lands, or gate true support behind the contract. Do not retain silent acceptance.
- **Acceptance:** request with `seed` is either independently reproducible in an engine test or produces a structured unsupported error; no 200 without one of those outcomes. **Risk:** legacy caller breakage. **Rollback:** temporary legacy mode emits diagnostic/deprecation event, never invisible ignore. **Dependencies:** P1-02.

#### P1-04 — Establish the minimum model/template capability inventory

- **Objective:** Extract the pre-existing renderer facts needed by budget/reasoning work without waiting for the full Phase 6 registry.
- **Evidence:** `APIHandler.chat_completion` resolves thinking/defaults; `render_chat_for_arch` and family-specific renderers determine whether a reasoning boundary, continuation form, and tool/template syntax exist.
- **Approach:** record, per currently supported model family/template, whether thinking can be enabled, whether its boundary is renderable/detectable, whether completion/reasoning tokens can be counted, and which current defaults/unsupported outcomes apply. This is an inventory and golden-fixture task, not a new capability abstraction.
- **Acceptance:** P5 can query a reviewed, source-linked inventory to decide whether a hard reasoning budget is possible; every unobservable boundary is explicitly `unsupported`, not inferred from an HTTP success. **Dependencies:** P0-03/04.

### Phase 2 — OpenAI compatibility adapter extraction

**Entry gate:** Phase 1 contract has backward-equivalence evidence.
**Exit gate:** Chat Completions core uses a dedicated parser/normalizer/capability/serializer boundary; existing endpoint behavior is retained or explicitly versioned.

#### P2-01 — Extract request parsing and schema validation

- **Objective:** Separate JSON intake and OpenAI request validation from `APIHandler` orchestration.
- **Approach:** create an adapter module with narrow request DTOs and structured validation errors; use official schema fixtures plus Colibri capability checks after syntactic validation.
- **Invariants:** body-size/security/auth behavior remains in HTTP layer; validator never invokes rendering/engine work; unknown inference-affecting parameters cannot disappear.
- **Acceptance:** differential tests show legacy accepted/rejected cases retain status/code/param unless intentionally changed and documented. **Dependencies:** P1-01/02.

#### P2-02 — Implement explicit extension and strict/legacy policy

- **Objective:** Make `top_k`, `min_p`, repetition penalty, template controls, thinking controls and other local controls explicit and conflict-safe.
- **Approach:** implement the §3.2 namespace decision and §3.3 compatibility-profile/alias registry. Support only aliases whose native capability exists, keep their source in provenance, expose a capabilities document, and reject unrecognized extension fields in strict mode.
- **Acceptance:** vLLM/llama.cpp aliases normalize only through an enabled/documented profile; `repeat_penalty` and `repetition_penalty` conflicts get a named 4xx; nested third-party `chat_template_kwargs` cannot alter sampling; every accepted extension appears in effective config. **Dependencies:** P0-02, P2-01.

#### P2-03 — Response/error/SSE serializer boundary

- **Objective:** Serialize completion, chunk, usage, tool delta, finish, `[DONE]`, and error objects from internal events rather than ad hoc handler dictionaries.
- **Approach:** retain wire compatibility first; model each event and map unsupported model capabilities to standard-shaped errors.
- **Acceptance:** schema validation and golden SSE transcripts pass; cancellation produces no malformed terminal event; request IDs/status/headers persist. **Performance:** allocation/serialization overhead is benchmarked against P0 baseline. **Rollback:** serializer selected by feature flag. **Dependencies:** P2-01.

### Phase 3 — Effective configuration and observability

**Entry gate:** P0 execution-effect baseline is available; Phase 2 adapter work may proceed in parallel.
**Exit gate:** a privileged operator can prove what was applied without inspecting sensitive prompts or source code.

#### P3-01 — Implement redacted effective-config telemetry

- **Objective:** Promote the Phase 0 execution-evidence record into redacted trace storage and retrieval tied to request ID, initially for the current gateway as well as the later adapter.
- **Approach:** bounded in-memory ring/optional structured log, redaction by default, authenticated access, schema versioning, retention limits. Preserve Phase 0's separate command-decode and execution-effect fields; add normalized/defaulted/provenance fields when Phase 1/2 layers become available.
- **Acceptance:** test proves requested, decoded/engine-applied, observed-effect, normalized when available, defaulted, rejected, and termination values are distinguishable; test proves API key and message contents are absent by default. **Dependencies:** P0-04.

#### P3-02 — Add runtime assertions at adapter/engine boundaries

- **Objective:** Detect ignored or malformed configuration propagation before response success.
- **Approach:** engine ACK carries accepted configuration/capabilities; adapter compares it to native request and fails closed for inference-affecting mismatch.
- **Acceptance:** fault-injection test causes a named server/configuration error and diagnostic record, never a normal success. **Risk:** engines lacking ACK or an observable effect probe. **Rollback:** initially report-only in controlled test mode, then enable fail-closed once all supported engines comply. **Dependencies:** P1-01, P3-01.

#### P3-03 — Scale and enforce Phase 0 qualification manifests

- **Objective:** Extend the already executable Phase 0 harness to all supported engines, regression suites, and CI/performance workflows; it is not the first implementation of qualification.
- **Acceptance:** every extended test suite refuses to run without a valid manifest and records restoration/cleanup result; manifest validation independently checks applied-value and effect evidence where a control claims support. **Dependencies:** P0-04, P3-01.

### Phase 4 — Native sampling and logit capabilities

**Entry gate:** P0 execution-effect baseline, Phase 1 contract, and P3-01 telemetry exist.
**Exit gate:** each released transform is one native implementation with math tests, runtime effect evidence, and measured overhead.

#### P4-01 — Refactor current sampler into ordered transform pipeline

- **Objective:** Preserve current temperature/top-p behavior while creating a testable transform chain.
- **Evidence:** `qwen36_sample.h` has a temperature/top-p sampler; other engines require individual audit before sharing code.
- **Acceptance:** bit-/token-equivalence for supported deterministic baseline configurations and documented allowed floating-point variance; no material regression beyond threshold derived in P0. **Rollback:** selectable old sampler until parity closes. **Dependencies:** P1, P3.

#### P4-02 — Add top-k and min-p as Colibri extensions

- **Objective:** Implement native truncation algorithms and expose them only through the extension policy.
- **Math:** top-k retains the K highest post-transform logits/probabilities; min-p retains tokens whose probability is at least `min_p * p_max`, then renormalizes. Define order with top-p and error on invalid combinations only where mathematically necessary.
- **Acceptance:** exact small-vocabulary oracle tests, property tests (monotonic retained sets), stress tests at production vocab size, telemetry showing applied values, and vLLM/llama.cpp alias-to-native equivalence tests. **Dependencies:** P2-02, P4-01.

#### P4-03 — Add frequency, presence, and repetition penalties

- **Objective:** implement each transform separately with declared native-token history scope.
- **Acceptance:** hand-calculated logits tests, prompt-versus-generated history cases, reset/isolation across requests and KV slots, `repetition_penalty`/`repeat_penalty` equality and conflict tests, and throughput/memory budget results. **Dependencies:** P2-02, P4-01.

#### P4-04 — Add logit bias and request-scoped RNG

- **Objective:** support valid OpenAI `logit_bias` and truthful `seed` behavior.
- **Approach:** validate token IDs against active tokenizer/vocabulary and finite bias range; use sparse bias lookup; seed a request-local PRNG once at admission.
- **Acceptance:** +/− bias and ban/force boundary tests, invalid-ID/model mismatch tests, reproducibility tests under the documented fixed environment, and concurrency isolation tests. **Dependencies:** P4-01.

### Phase 5 — Generation, stopping, reasoning, and accounting

**Entry gate:** P0-04 execution-effect baseline, P1-02 configuration resolution, P1-04 minimum reasoning/template inventory, and P3-01 telemetry are available. Phase 4 sampling work is explicitly not a gate.
**Exit gate:** budgets, finish reasons, usage, and stop behavior are native-accounted and model-qualified.

#### P5-01 — Completion/context budget ledger

- **Objective:** account for prompt, generated, visible, reasoning, cached, and truncated tokens with unambiguous ownership.
- **Acceptance:** context-boundary and clamp cases produce correct `length`/context errors and usage fields across stream/non-stream; existing client compatibility cases remain; qualification captures native count/termination evidence, not merely adapter input. **Dependencies:** P0-04, P1-02, P3-01.

#### P5-02 — Reasoning controls and thinking budget

- **Objective:** separate effort policy, template support, reasoning boundary detection, and optional hard `max_thinking_tokens` extension.
- **Invariants:** only advertise a hard budget where the model/template can identify the boundary natively; never silently turn an answer into hidden reasoning.
- **Acceptance:** per-family golden prompts and token-ledger tests cover supported, unsupported, default and contradictory controls. A hard thinking budget is released only for inventory entries with a verified native boundary/count path. **Dependencies:** P1-04, P5-01, P3-01.

#### P5-03 — Native stop policy

- **Objective:** define stop precedence among EOS, token/byte stops, grammar completion, tool completion, caller cancellation, and limits.
- **Acceptance:** split-chunk, UTF-8, overlapping stops, leading stops, stream/non-stream, tool/reasoning boundary, and cancellation tests; final reason and usage agree. Grammar/tool precedence is initially documented as a pending integration point and becomes a release gate only with P7's respective capability. **Dependencies:** P5-01.

### Phase 6 — Chat templates and extended inference controls

**Entry gate:** P1-04 minimum inventory and P2-01 adapter request model exist.
**Exit gate:** template selection and local controls are explicit, fingerprinted, allow-listed, and tested per model family.

#### P6-01 — Model/template capability registry

- **Objective:** declare supported roles, modalities, tool protocol, thinking modes, continuation, constraints, and allowed template args per loaded model/template.
- **Acceptance:** model discovery and validation derive from the same registry; a model cannot claim a capability with no renderer/engine test. The Phase 6 registry supersedes and preserves P1-04 inventory entries. **Dependencies:** P1-04, P2-01.

#### P6-02 — Golden renderer corpus and safe template controls

- **Objective:** preserve template byte behavior while allowing selected model-owned arguments.
- **Acceptance:** golden fixtures cover system/developer ordering, assistant continuation, history reasoning, tool calls/results, multimodal content where supported, and invalid role/content combinations. Raw client templates remain refused. **Dependencies:** P6-01.

### Phase 7 — Tools, structured output, and streaming conformance

**Entry gate:** config propagation and renderer capabilities are observable.
**Exit gate:** declared supported tool/structured/stream combinations have protocol and runtime proofs.

#### P7-01 — Tool-call conformance

- **Objective:** validate schemas, IDs, argument serialization, tool messages, tool choice, strictness, and parallel calls by model capability.
- **Acceptance:** official SDK fixture plus raw HTTP tests cover zero/one/multiple calls, malformed model output, truncated calls, forced/required/none choice, and streamed deltas. **Dependencies:** P2/P6.

#### P7-02 — Strict structured output

- **Objective:** make JSON mode/schema output truthful and enforceable.
- **Acceptance:** generated output is validated against the requested JSON Schema in integration tests; unsupported engines receive explicit errors rather than a best-effort success. **Dependencies:** P4/P6.

#### P7-03 — SSE and cancellation protocol harness

- **Objective:** validate ordering, chunk shapes, usage option, finish reason, `[DONE]`, broken connection cancellation, and backpressure.
- **Acceptance:** golden event streams parse with official SDKs and a raw SSE validator; cancellation stops test-owned generation within a bounded time. **Dependencies:** P2-03/P5.

### Phase 8 — Real-client integration and compatibility certification

**Entry gate:** declared Chat Completions scope has conformance tests.
**Exit gate:** certification is published per engine/model/template/backend version, never globally inferred.

#### P8-01 — Official Python and Java SDK suites

- **Objective:** exercise supported fields through actual SDK serialization and stream parsers against an isolated local server.
- **Acceptance:** pinned SDK integration suites cover successful, invalid, unsupported, streaming, tool, structured, and model-capability cases. **Dependencies:** P0-02/P7.

#### P8-02 — Spring AI, Brewer, and raw HTTP suites

- **Objective:** distinguish application client-construction defects from Colibri behavior.
- **Approach:** capture outbound JSON fixtures, verify effective config, and include corrected top-level parameter scenarios separately from extension misuse.
- **Acceptance:** each client has a reproducible compatibility report naming version, request payload, expected result, effective config evidence, and limitations. **Dependencies:** P3/P7.

#### P8-03 — Publish compatibility levels

- **Objective:** define labels such as `core-chat`, `tools`, `structured-output`, `reasoning-extension`, each qualified by model family and backend.
- **Acceptance:** no website/API document uses “OpenAI-compatible” without link to its exact tested level and exclusions. **Dependencies:** P8-01/02.

### Phase 9 — Performance, regression, migration, and rollback

**Entry gate:** a candidate has passing behavior conformance.
**Exit gate:** release candidate passes measured performance/backward-compatibility gates and reversal is rehearsed.

#### P9-01 — Performance and concurrency qualification

- **Objective:** compare adapter and native-feature overhead to P0 baselines under isolated qualified workloads.
- **Acceptance:** TTFT, prefill, decode throughput, RSS, cache reuse and queue behavior meet thresholds derived from the recorded baseline; regressions are attributed or block release. **Dependencies:** P0-04/P4–P7.

#### P9-02 — Legacy migration and rollback

- **Objective:** protect existing CLI/Python/HTTP clients and current model engine paths.
- **Approach:** staged feature flags/versioned adapter selection, compatibility aliases with telemetry, migration guide, and a rollback that preserves data/model/KV safety.
- **Acceptance:** upgrade/downgrade tests retain current valid requests; rollback rehearsal restores former behavior without model conversion or cache corruption. **Dependencies:** P2–P8.

### Phase 10 — Documentation and release readiness

**Entry gate:** certification and performance artifacts exist.
**Exit gate:** supported scope, examples, limitations, diagnostics, and rollback have release-owner approval.

#### P10-01 — Publish generated capability documentation

- **Objective:** generate docs from the same capability/compatibility ledger used by validation and testing.
- **Acceptance:** `docs/api.md`, `docs/api-reference/openapi.json`, client examples, extension policy, migration guide, and per-model matrix agree in CI. **Dependencies:** P8/P9.

#### P10-02 — Release checklist and post-release audit

- **Objective:** require model-qualified evidence before a compatibility claim and revalidate after release.
- **Acceptance:** signed checklist links all P0–P9 evidence, open deviations, rollout flags, monitoring, and rollback owner. **Dependencies:** P10-01.

### Phase 11 — Optional llama.cpp-compatible inference and token selection (deferred)

**Entry gate:** the applicable core enhancements in Phases 0–10 are implemented, qualified and released, including the native sampler, parameter propagation, model defaults, observability and regression gates. This is a downstream, optional phase; none of the earlier phases depends on it.
**Exit gate:** an explicitly enabled, model- and backend-qualified llama.cpp compatibility mode has independently measured numerical, sampling and token-selection parity, with documented limitations. The ordinary Colibri path remains unchanged by enabling this feature in the product.

#### P11-01 — Opt-in llama.cpp inference compatibility (`COLI_LLAMA=1`)

- **Status:** Not started; deferred until the core roadmap is complete. **Dependencies:** P10-02 and completion of the applicable P0–P10 qualification obligations. The inherited work-item contract in §6 applies.
- **Objective:** offer a reference-compatible token-selection mode within Colibri, not a second inference engine. OpenAI protocol compatibility and native capability enhancements remain unconditional; they neither require nor imply numerical or token-selection equivalence with llama.cpp.
- **Activation:** only explicit `COLI_LLAMA=1` selects the optional mode. With the setting absent, Colibri continues its normal native behavior, including all released enhancements. No separate native-mode switch or duplicate native flow is required. Resolve the opt-in once at initialization through the existing native configuration/policy infrastructure; avoid scattered flag checks or duplicated sampler/engine implementations. Unsupported settings, models, backends or reference semantics must be rejected explicitly rather than silently reverting to native behavior while claiming compatibility.
- **Approach:** pin an exact llama.cpp revision and execution configuration. Establish an apples-to-apples baseline with identical GGUF content, vocabulary/token IDs, rendered input, model/quantization interpretation, effective context, position and cache semantics, precision, backend, batch/thread settings and generation history. Inventory actual reference defaults and sampler order, not just similarly named fields. Reuse the qualified P4 transforms for temperature, top-k, top-p, min-p, presence/frequency/repetition penalties, penalty history, logit bias and request-scoped RNG. Align their mathematical effects, tie-breaking, filtering, normalization, random draws and ordering; align constraints/stops and model defaults where applicable without overriding explicit valid request values or redefining OpenAI fields. The existing §3.3 alias policy is independent of this opt-in. If raw neural logits still differ, investigate the responsible numerical paths (including weight conversion, accumulation and routing) and introduce narrowly scoped reference-equivalent policies only where evidence requires them.
- **Tests/acceptance:** qualify separately (1) matched-input raw logits, routing and logically aligned state; (2) mathematical effects of every transform on fixed logits and histories; (3) controlled generation with a common sampler and random draws; (4) native sampler token selection and end-to-end generation. Aim for byte-identical numerical results and identical token sequences under precisely pinned comparable deterministic conditions; report exact parity, bounded numerical agreement, discrete disagreements and unsupported cases separately. Derive and approve any nonzero bounds before comparative measurement; never fit tolerances to observed mismatches or claim universal bit identity across hardware. Publish per-model/backend evidence and refuse unqualified parity claims. Include regression tests proving that leaving the opt-in unset preserves the ordinary enhanced Colibri path, and that caches, state, RNG and effective configuration cannot leak between incompatible policies. Shared safety, observation, resource admission and cleanup requirements remain mandatory.
- **Comparative research:** after qualification, use representative bulk workloads with independent correctness tests to evaluate ordinary Colibri, opt-in Colibri and the pinned llama.cpp reference. Separate teacher-forced numerical comparisons, common-sampler trajectories and each engine's native generation. Test four outcome hypotheses for ordinary Colibri: equally accurate despite numerical differences (retain); consistently better (investigate and preserve justified advantages); consistently worse (identify and correct responsible defects or degradation); or unexplained instability under identical conditions (investigate reproducibility and integrity). Report uncertainty and workload-specific outcomes; neither numerical disagreement alone nor better output excuses a proven arithmetic or state defect.
- **Deliverables/rollback:** versioned reference and parity manifest, source/effective-policy map, qualified numerical and sampler tests, comparative results, capability documentation and regression/performance evidence. Rollback is removal of the opt-in followed by safe reinitialization; never reuse incompatible live or persisted inference state. No existing enhancement is gated on delivery of this optional phase.

## 7. Reference ledger

| Reference | Revision/section to pin in P0 | Architectural implication |
|---|---|---|
| [OpenAI Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) | `POST /chat/completions`, request/response/chunk/error schemas; accessed 2026-11-30 | Primary protocol semantics for `temperature`, `top_p`, budgets, stops, tools, `n`, logprobs, streaming and usage. Model-dependent support requires Colibri capability validation. |
| [OpenAI OpenAPI specification](https://github.com/openai/openai-openapi) | generated OpenAPI 3.1 `openapi.yaml`/`openapi.json`, exact commit to be pinned | Primary machine-readable contract; generate/validate narrow fixtures from a recorded revision. |
| [OpenAI Python SDK](https://github.com/openai/openai-python) | exact release/commit to be pinned | Official client integration and stream parsing fixture; test `base_url` replacement and generated request shape. |
| [OpenAI Java SDK](https://github.com/openai/openai-java) | exact release/commit to be pinned | Official Java client fixture, relevant to Spring/Java integrations. |
| [OpenAI API documentation](https://developers.openai.com/api/docs) | Chat, streaming, structured outputs and reasoning guidance as applicable | Semantic cross-check and client-facing documentation source. |
| [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) | Extra Parameters and Chat API sections, including `top_k`, `min_p`, `repetition_penalty`, and `chat_template_kwargs`; exact commit/version to be pinned | Comparative interoperation source: support selected aliases only through §3.3 capability/profile/conflict policy; do not treat them as OpenAI fields. |
| [vLLM implementation](https://github.com/vllm-project/vllm) | OpenAI protocol/sampling source revision to be pinned | Compare validation, capability gating, defaults and streaming architecture—not protocol authority. |
| [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) | Server params/sampler order, `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, penalties, seed, grammar and template-kwargs documentation revision | Comparative interoperation source for local sampler aliases, capability reporting and schema-constrained generation. Colibri owns its own sampler order and token-history semantics. |
| [Hugging Face generation configuration](https://huggingface.co/docs/transformers/en/main_classes/text_generation) | logits processors/warpers, top-k/top-p/min-p/repetition sections | Comparative definitions for native sampling algorithms and ordering research; verify exact semantics rather than copy defaults. |
| [Hugging Face chat templating](https://huggingface.co/docs/transformers/en/chat_templating) and [template tools/documents](https://huggingface.co/docs/transformers/main/chat_template_tools_and_documents) | `apply_chat_template` and template kwargs | Template kwargs are renderer variables, not standard inference controls; supports allow-list/fingerprinting design. |

## 8. Test strategy and acceptance rules

Tests must prove both propagation and effect. Text quality alone is never proof that a sampler parameter, budget, template argument, or backend was applied.

| Layer | Required coverage |
|---|---|
| Unit/mathematical | tiny fixed logits for every transform; exact probability/retained-set/penalty oracle; RNG and token-history invariants; invalid floats/NaNs/IDs. |
| Property/fuzz | request normalization conflicts; JSON/schema/tool inputs; stop overlaps; random valid/invalid parameter combinations; no silent inference-setting drops. |
| Adapter contract | OpenAPI-derived shape fixtures, errors/status/code/param, default and null semantics, strict/legacy namespace behavior. |
| Native contract | default provenance, capability resolution, immutable request serialization, engine ACK mismatch, redaction. |
| Template/tokenizer | byte-level golden renderings plus tokenizer counts for each supported model family and continuation/tool/reasoning histories. |
| Streaming | JSON and SSE transcript schemas, deltas, finish reasons, usage, tool deltas, `[DONE]`, cancellation and disconnect. |
| Integration | official Python SDK, official Java SDK, Spring AI, Brewer, raw HTTP; record actual outbound request separately from server behavior. |
| Runtime/UAT | qualified real-model tests prove configuration propagation and a measurable mathematical/runtime effect. |
| Performance | qualified pre/post TTFT, prefill, decode, RSS, cache, queue and adapter serialization results, per backend/model. |
| Regression | full existing gateway/template/tool/embedding/image suites; CPU fallback and current quantized paths remain supported. |

## 9. Risks, non-goals, and decision gates

- **No wholesale rewrite:** incremental extraction is preferred. A rewrite requires evidence that small seams cannot preserve existing tested paths.
- **No automatic template promotion:** `chat_template_kwargs` is not a bag of hidden sampling options. Client nesting errors remain client errors unless a documented Colibri extension says otherwise.
- **No blanket model claim:** tool use, reasoning, structured output, logprobs, modalities and chat templates are capability-qualified per model.
- **No adapter-side sampler:** Python filtering/rejection after token selection would create wrong probabilities, accounting, performance and backend parity.
- **No silent seed/no-op:** inference-affecting parameters must be applied with provenance or rejected. An explicitly documented non-inference hosted bookkeeping no-op is the narrow exception.
- **No unqualified experiments:** missing backend/config/instrumentation evidence aborts the run rather than yielding plausible but invalid results.
- **No performance target invented in advance:** P0 measured baselines establish thresholds; backend dispatch must be proven at runtime, not inferred from compilation.

The Phase 0 architecture review must explicitly decide: the extension spelling; strict/legacy default; which OpenAI spec revision and SDK releases are certified; whether `max_tokens` remains an accepted legacy alias; the first supported model/template certification set; and whether legacy accepted-but-ignored `seed` transitions directly to rejection or via a logged compatibility window.
