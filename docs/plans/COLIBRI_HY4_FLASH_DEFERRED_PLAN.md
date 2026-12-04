# Colibri: Hy4 Flash native inference research plan

**Status:** Deferred / proposal only  
**Recorded:** 2026-12-04  
**Suggested destination:** `docs/plan/COLIBRI_HY4_FLASH_DEFERRED_PLAN.md` (use the repository's established `docs/plans/` directory if appropriate)  
**Repository:** `kreem22/colibri`, research branch `feature-IQ2_XXS`  
**Reference checkpoint for this assessment:** `e6b082adddf8eb59d40d5d0d35429805f93bc64c`

## 1. Intent and sequencing

Hy4 Flash Free, used as an external coding/research agent, demonstrated encouraging behaviour during Colibri C30e investigations. The long-term question is whether its downloadable model family can serve as a local inference provider for Brewer via Colibri, using disk-backed experts and Engram memory on modest hardware.

This is a research opportunity, not a commitment that the hosted service's intelligence or speed can be reproduced locally. The hosted model's exact checkpoint, precision, serving configuration and prompt policy are unknown.

**Do not start Hy4 implementation or download large checkpoints as part of the current C30e assignment.** Finish the current E1 research and qualification obligations, then continue the approved E2/C31 roadmap. Revisit Hy4 after the core orchestration research is sufficiently mature and the owner explicitly authorizes a new workstream.

## 2. Model facts and candidate artifacts

The current Tencent model card reports approximately **220B total parameters**, including approximately **64B Engram parameters**, and **12B active parameters per token**. An earlier conversation used 224B; use the publisher's 220B figure until exact checkpoint tensor accounting establishes a different convention.

| Property | Published architecture |
|---|---|
| Model type | `hy_v4_flash` (verify actual config and GGUF identifiers) |
| Backbone | 42 layers: one dense, 41 MoE |
| Routed experts | 512 per MoE layer, 16 selected per token, one shared expert |
| Hidden / expert latent width | 3072 / 1536 |
| Attention | Sliding-window and indexed sparse attention; MLA-style projections |
| Memory | Hashed bigram/trigram Engram lookups |
| Residual mixing | iHC / hyper-connection-related mechanisms; verify exact equations |
| Drafting | DFly2, five draft layers, shares target KV and sparse indices |
| Advertised context | 1,048,576 tokens; not a local hardware guarantee |
| Modalities | Text and image; initial Colibri scope should be text only |

Sources: [Tencent model card](https://huggingface.co/tencent/Hy4-flash), [official implementation](https://github.com/Tencent-Hunyuan/Hy4-flash), [FP8 miniature fixture architecture comparison](https://huggingface.co/tiny-random/hy4-flash-fp8).

### Candidate downloads

| Repository | Role | Approximate size / note |
|---|---|---|
| [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) | Official instruct checkpoint, high-precision reference | ~440 GB |
| [tencent/Hy4-flash-FP8](https://huggingface.co/tencent/Hy4-flash-FP8) | Official mixed-precision instruct checkpoint | ~287 GB |
| [tencent/Hy4-flash-base](https://huggingface.co/tencent/Hy4-flash-base) | Pretrained reference; not first choice for Brewer | Large, not required initially |
| [AtomicChat/Hy4-flash-GGUF](https://huggingface.co/AtomicChat/Hy4-flash-GGUF) | Candidate low-bit expert representation with separate SSD-backed Engram | Publisher describes ~49 GB network weights plus separate Engram file; plan provisionally for ~85 GB total, verify exact selected variant and sidecars |
| [tiny-random/hy4-flash](https://huggingface.co/tiny-random/hy4-flash) | Miniature development fixture | Verify current file sizes and reference runtime |
| [tiny-random/hy4-flash-fp8](https://huggingface.co/tiny-random/hy4-flash-fp8) | Miniature FP8 fixture | ~87 MB weights, ~96.5 MB repository at review |

A random fixture is useful for structural and numerical validation, not a quality benchmark. Its reduced geometry is not automatically representative of every production feature. The FP8 fixture publisher reports SGLang validation, not a generally released Transformers implementation. Pin a working upstream reference revision and verify fixture coverage.

Checkpoint sizes are estimates, not free-space guarantees. Before downloading, enumerate every required shard, Engram sidecar, tokenizer, configuration, license and any draft/vision files. Pin revision, record full hashes and review Tencent's license and derivative distribution terms. Do not download every quantization into one local directory.

## 3. Target hardware and storage strategy

- MacBook Air M4: 16 GB unified RAM, 512 GB internal SSD, roughly 100 GB internal free space at discussion time. CPU and GPU share physical memory.
- Samsung Portable SSD T7, 1 TB, model MU-PC1T0T, USB 3.2 Gen 2 (10 Gbps). Manufacturer-rated sequential throughput up to 1050 MB/s read and 1000 MB/s write. Actual expert and Engram lookup throughput is unmeasured. [Samsung product specifications](https://www.samsung.com/in/memory-storage/portable-ssd/portable-ssd-t7-non-touch-1tb-gray-mu-pc1t0t-ww/).
- Use the external SSD for large checkpoints, Engram data and conversion intermediates. Keep internal space available for macOS, development and swap. Verify filesystem, available capacity, negotiated USB speed and stable mount path before use. No formatting, repartitioning or deletion is authorized by this plan.

Suggested directory layout (volume name is a placeholder):

```text
/Volumes/<T7_VOLUME>/colibri-models/
  hy4/
    metadata/
    tiny/
    reference/       # only if later approved
    quantized/       # one selected checkpoint + required sidecars
    evidence/        # local private evidence; not committed
    work/            # bounded conversion scratch, if required
```

When authorized, use a pinned HF revision and explicit destination. Example for the tiny fixture only:

```sh
MODEL_ROOT='/Volumes/<T7_VOLUME>/colibri-models/hy4'
# Replace placeholder with actual mounted path; verify mount and space first.
hf download tiny-random/hy4-flash-fp8 --revision <PINNED_COMMIT> \
  --local-dir "$MODEL_ROOT/tiny/fp8"
```

Confirm the installed Hugging Face CLI's cache behaviour; direct large caches and intermediates to the external volume, not the internal SSD. Start with metadata and a tiny checkpoint. A full source checkpoint plus FP8 plus GGUF plus conversion temporaries may exceed actual available capacity even on a 1 TB drive.

## 4. Colibri reuse assessment

Source inspection of `feature-IQ2_XXS` found no native Hy4 family registration or dedicated engine. Existing pieces offer useful precedents but do not constitute compatibility.

| Existing component | Potential reuse | Required Hy4-specific work |
|---|---|---|
| `c/family_registry.py` | Family discovery, resource planning, capability declarations | Config mapping, dimensions, limits, runtime capability handshake |
| `c/deepseek_v41.c`, `c/tools/prepare_dsv41.py` | Disk-backed Engram access, expert streaming, sparse attention and state handling precedents | Exact Hy4 hash/token map, bucket geometry, embedding layout, convolution/gating and attention contracts |
| `c/hyper_connections.h` | Residual mixing utilities | Verify iHC equations and ordering rather than assume equivalence |
| `c/gguf.h`, `c/tools/gguf_reader.py`, `c/tools/gguf_import.py` | Container parsing and import framework | Hy4 tensor inventory, architecture ID, metadata, split files and Engram sidecar mapping |
| `c/ggml_quants.h` | CPU quantized kernels including IQ2_XXS | Verify actual per-tensor quantization types, scale layout and shapes |
| `c/expert_store_registry.c` / `.h` | Expert storage and ownership infrastructure | Hy4 latent projection, expert addressing, caching, admission and lifetime |
| `c/backend_metal.mm` / `.h` | Metal execution and resource registration | Model-specific kernel eligibility, memory bounds, correctness and fallback |
| Existing gateway / CLI | OpenAI-compatible serving and integration | Tokenizer, chat template, special tokens, reasoning/tool protocol, cancellation and errors |

Repo references: [family registry](https://github.com/kreem22/colibri/blob/e6b082ad/c/family_registry.py), [DeepSeek V4.1 design](https://github.com/kreem22/colibri/blob/e6b082ad/docs/deepseek-v41.md), [Engram preparation](https://github.com/kreem22/colibri/blob/e6b082ad/c/tools/prepare_dsv41.py), [Metal backend](https://github.com/kreem22/colibri/blob/e6b082ad/c/backend_metal.mm).

### Proposed architecture (not approved implementation)

Prefer a dedicated native Hy4 engine (provisional name `c/hy4.c`) with shared helpers where contracts truly match. Do not duplicate existing expert storage, quantization, allocation, telemetry or protocol implementations. Do not overload `qwen36.c` with unrelated Hy4-specific branches.

```mermaid
flowchart TD
    B[Brewer ChatClient] --> G[Colibri gateway / CLI]
    G --> H[Proposed Hy4 engine]
    H --> D[Dense trunk / attention / residual mixing]
    H --> R[Latent MoE router]
    H --> E[Engram hash lookup]
    R --> C[Bounded expert cache]
    E --> T[Bounded Engram row reader]
    C <--> S[Samsung T7: weights and experts]
    T <--> S2[Samsung T7: Engram sidecar]
    D --> X[CPU / qualified Metal backend]
    C --> X
    X --> O[State and logits]
```

Treat this as a logical decomposition, not a permanent CPU/GPU assignment. Reuse future C31 scheduling interfaces when qualified. Hardware scheduling remains below the Metal abstraction.

## 5. Feasibility: storage is not memory, and active parameters are not I/O

The T7 can hold a selected quantized Hy4 checkpoint if sufficient space remains. That does not establish that its resident dense trunk, attention state, hot expert cache and scratch fit in 16 GB RAM.

Engram is attractive because an enormous learned table may require relatively small indexed row reads. The exact Hy4 row count, row width, scaling, lookup pattern and data locality must be established. Do not apply DeepSeek V4.1's bytes/token figures to Hy4.

Budget separately:

```text
Resident budget = dense weights + attention/context state + hot expert cache
                + Engram cache + scratch + runtime overhead + OS headroom

Uncached bytes/token = expert cache-miss bytes + Engram miss bytes
                     + any streamed dense or other weights

I/O-only token-rate ceiling = measured effective read bytes/second
                             / uncached bytes/token
```

For illustration, at 850 MB/s effective throughput (hypothetical, not a T7 measurement):

| Uncached reads per token | Read time | I/O-only ceiling |
|---:|---:|---:|
| 250 MB | 0.29 s | 3.4 tok/s |
| 500 MB | 0.59 s | 1.7 tok/s |
| 1 GB | 1.18 s | 0.85 tok/s |
| 2 GB | 2.35 s | 0.43 tok/s |

Actual throughput also depends on compute, seek/random-read latency, page faults, cache locality and overlap. No Hy4 inference speed is predicted by these examples. More storage is not more RAM. GPU zero-copy registration is not evidence of negligible residency or pressure.

## 6. Phased research plan (deferred)

| Phase | Work | Exit evidence |
|---|---|---|
| H0 | Metadata, license, format inventory, reference revision, resource model | Exact supported/unsupported mechanisms; full tensor/sidecar manifest; estimated resident budget and stop criteria |
| H1 | Tiny fixture and independent reference execution | Reproducible tokenization, fixed-input layer and operator outputs; malformed-input rejection |
| H2 | CPU-first text backbone | Latent MoE routing, shared expert, attention/indexer, iHC and Engram against reference; fixed-token logits/state comparisons |
| H3 | GGUF/FP8 storage and external SSD streaming | Exact offset/type/scale validation; bounded cache; measured cold/warm expert and Engram reads; safe missing-device/short-read handling |
| H4 | Real checkpoint feasibility spike | Explicit authorization; one isolated instance; actual peak footprint and memory pressure; bounded tokens; deterministic cleanup |
| H5 | Backend acceleration | Independently qualified CPU/Metal kernels, actual backend provenance, fallback and post-submit fault evidence; no silent failures |
| H6 | Serving and Brewer integration | Correct chat template, reasoning/tool calls, streaming, cancellation, error visibility and regression tests |
| H7 | DFly2 and orchestration | Ordinary/verify state and token equivalence, accept/reject restoration; measured benefit and resource-aware scheduling |
| H8 | Longer context / vision (optional) | Separate approved resource and numerical qualification; no promise of 1M context on 16 GB |

The CPU-first reference path is essential. Before using speculation, demonstrate ordinary decoding correctness. Any numerical tolerance must have a justified contract and independent review. A quantized model's output quality must be evaluated separately from whether its engine executes correctly.

### Storage experiment requirements

Use small bounded fixtures initially, then representative expert-sized reads and Engram row-sized lookups. Record request size, cache hit/miss, read latency distribution, throughput, page faults, process RSS/physical footprint, Metal allocated size, memory pressure, compression and swap deltas. Separate cold and warm cache arms, preserve comparable baselines, and avoid destructive cache clearing or service interruption. Sequential read benchmarks alone are insufficient.

### Failure and governance requirements

- No silent allocation failure, short read, missing shard, unexpected drive disconnect or unexplained fallback. Reject incomplete results; return actionable errors where supported.
- Avoid unbounded caches, full-model duplicate allocations and eager registration of large weight ranges without evidence of resource safety.
- Use explicit process ownership, targeted cleanup and predeclared stop conditions. Never terminate unrelated inference services.
- Preserve exact source/binary/model/config hashes, scripts and expected machine-verifiable outputs. Keep private model data and raw dumps outside Git in a durable location.
- Separate diagnostic authorization from independent qualification. A successful command, initialization or manifest is not proof of correct inference.
- Keep one authoritative Hy4 research record once the workstream begins; do not generate a new plan per discovery. Preserve existing C30e history unchanged.

## 7. Return to current Colibri work

The Hy4 investigation is parked. The active work remains C30e E1 on `feature-IQ2_XXS`, with its authoritative record at:

`docs/experiments/C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md`

At the reported and remotely inspected checkpoint `e6b082ad`:

- CPU minimal inference succeeded; ordinary CPU comparison completed.
- Metal ordinary arm stopped at the resource threshold; no complete matched comparison, reject arms or target state parity result exists.
- Existing state trace is hash-only, and numeric KV/DeltaNet comparison remains a gap.
- Current assignment: investigate resource-pressure phases and prepare bounded numeric state evidence; preserve reproducible harnesses. Start with source and small fixtures, not another full-model launch.
- E1 is unqualified. Preserve frozen artifacts and the speculation safety gate. Do not begin E2/C31 before their existing gates and approval.

**Resume this deferred Hy4 plan only on explicit owner instruction.** The objective is a reliable and useful local inference engine, not merely a demonstration that a very large model can be opened from disk.
