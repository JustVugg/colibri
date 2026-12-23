# Transfer landscape (source inspection, not benchmark evidence)

Colibri base `ab98f29f`; donor `f84e14b1`; independently fetched llama.cpp
HEAD `16f090f92c0e2ac6dfddcaf93589a9b158c598c7`. No llama.cpp checkout is
embedded in Colibri: GGUF interoperability is not shared execution code.
The donor's old llama pin `288115...` returned HTTP 404 for the requested
sampling source; it is **not** credited as independently verified here.

| Pathway | Actual Colibri locus | Actual llama.cpp locus at fetched pin | Transfer boundary / existing solution |
|---|---|---|---|
| Loading | `c/family_registry.py`, `c/qwen36.c` GGUF loader, `c/gguf.h` | `src/llama-model-loader.cpp` | Validate tensor geometry/format; no loader change proposed |
| GPU kernels | `c/backend_cuda.cu`, `c/cuda_bd.cuh`, `c/qwen36_cuda_chain.h`; Metal `c/metal/qwen36.metal` | `ggml/src/ggml-cuda/ggml-cuda.cu:ggml_cuda_mul_mat` | Hardware/kernel specific; exact-float dispatch cannot be assumed for Q8 activation paths |
| Quantisation | `c/qwen36_tier.c`, GGUF row formats | model loader and ggml CUDA dispatch | Same Q5/Q6 name does not prove arithmetic/layout equivalence |
| KV/cache | `c/qwen36.c` ring, DeltaNet state, `COLI_KV_PREFIX` | `src/llama-memory.cpp`, `src/llama-context.cpp` | `Q36_KV_RING`, prefix reuse already exist; Dory recurrence aliases differ |
| Batching | `c/family_registry.py` bounded Q38 rows; Q36 chain/mux | `src/llama-context.cpp` `n_batch/n_ubatch` | Existing physical batch control; larger chunks trade cancellation latency against throughput |
| Memory/offload | `c/qwen36_tier.c` upload-at arena, `GPU_BACKENDS.md` | `common/arg.cpp` GPU layers; model loader mmap | Qwen already has arenas; Dory byte saving is not incremental recipient saving |
| Prefill/decode | Q36 chain, `serve_sample`, `serve_mux` | context decode and server context batching | Sampler screen excludes forward computation; no token/s inference claim |
| Context handling | Q36 attention ceiling 262144/default 8192 and ring rollback | context KV-unified/sequence controls | Match context/state, do not shrink workload to obtain gain |
| Concurrency | Q36 `KV_SLOTS`/`serve_mux` | `tools/server/server-context.cpp` slots | Research parallelism is not concurrent GPU timing |
| Scheduler | `c/openai_server.py:GenerationScheduler` | server context queued prompt/decode processing | Async enqueue timing is not completed-work latency |
| Warmup/unload | `c/openai_server.py` worker lifecycle/load failures | server context `handle_sleeping_state/load_model`, `--sleep-idle-seconds` | Cold/warm must be measured separately; no lifecycle patch proposed |
| Recovery | Q36 prefix/ring restoration; gateway `parse_load_fail` | server context destroy/reload after sleep | Reload and cancellation tests required before serving promotion |
| Sampling | `c/qwen36_sample.h`, private Inkling/Q38 routines | `src/llama-sampler.cpp` top-p/dist | llama uses `std::discrete_distribution`, not libc rand/CDF coupling; no drop-in sort/RNG equivalence |

Fetched source anchors: llama context lines 324–377 (flash attention, microbatch,
KV unified); server context 1138 (async timing), 1172–1187 (sleep/reload);
common args 1660 (microbatch), 2786 (GPU layers), 3633 (prompt cache);
llama sampler 245 (`std::discrete_distribution`), 1726 (top-p constructor);
CUDA 2215 (matmul). These source reads establish applicability only.

## Ranked frontier and cascade graph

1. M03 stable host radix: runtime mechanism, Q36 shared contract; low test cost,
   highest immediate confidence/coverage per effort. Test-only qualification first.
2. M01/M02 packed extraction: kernel/backend mechanism; conditional on actual
   formats 113/114 and exact-float route. Inventory first, GPU admission later.
3. Batch policy: runtime + architecture-family semantics. Existing knobs before
   patches; state/cancel gates before throughput.
4. Arena: backend + lifetime mechanism. Qwen already implements upload-at;
   close duplicate implementation, not the entire memory research line.
5. Q-norm-scale: model/arithmetic-specific; do not port Dory reduction trees to
   generic RMSNorm. Deferred absent target equivalence.

Dependency edges: provenance → route inventory → mechanism oracle → paired screen
→ model correctness → short/long serving → regression → reviewed PR → promotion.
Packed extraction → larger sampler time fraction → reassess M03, **not additive
speedups**. Arena capacity → possible larger batch/KV → cancellation/memory
requalification. Batch → kernel geometry → recheck packed resource limits.
Sampler → increased transient scratch → measure peak RAM before promotion.

No production improvement is accepted in this screen, so bottleneck reevaluation
remains a follow-on measurement, not an invented cascade of gains.

## Current qualification frontier (2026-11-29)

M03 has retained-path, workload-specific measured evidence; this does not
change the original screen's scope or establish another model's gain.
G5 remains HOLD. Cheapest decision-changing next work is V4 link-provider
closure analysis, then a separately frozen link-only discrimination.
The Windows/LTO=0 C continuation stopped before native execution; retrying
the full suite now would pay cost without a new discriminating hypothesis.
NO_CHANGE preserves the negative and all cached artifacts. A minimal
test-link dependency repair is only a hypothesis until complete symbol closure
and matched original/repaired commands are checked. Enabling LTO, disabling
backends, stubbing symbols or dropping inventory entries are not substitutes.

Targeted prefix-store fixture geometry is now discriminated (six unchanged
contracts and nine routing/native checks), but original Python Make/Vulkan
full-context negatives remain open. Recipient HTTP/tools/cancel/default/
rollback admission stays disabled. No inference reprofiling or GPU job is
released by these CPU qualification results.

V4 cached-object union now confirms all11 missing project symbols from18
sealed link objects. Conservative transitive source frontier reaches10
provisional units and flags3 duplicate layer exports. Rank exact preprocessing
of the conflicting provider ahead of compilation. Conditional two-arm
link plan is frozen but source admission HOLD; no blind unit sweep or inferred
missing-object closure. See`V4_SYMBOL_CLOSURE.md`.

Exact child-configuration resident preprocessing now confirms **five**
conflicting layer definitions (including post-#undef load/free wrappers).
The source three-name prediction fails and is preserved; additive plan stops
before compilation. NO_CHANGE ranks above whole-resident linkage. Scope an
unchanged-body two-accessor helper split after source-generation authority
is established, then separate export/behavior qualification; nine other
original missing names remain open. See`V4_RESIDENT_PREPROCESS.md`.

Source-route blocker now resolved locally: docs, direct compile rules and
retained Git diffs support maintenance of checked-in amalgamation; original
generator not recovered. Keep generated-labelled metadata/production lists
unchanged. Next rank is private unchanged-body two-accessor packaging under
the frozen180s helper-only qualification, not full-link retry. It is not
implemented/executed; nine other missing symbols and all G5 gaps remain.

Private helper qualification now passes exact object symbols,12,967 CPU
checks, retained preprocessed ownership and stand-in dependency checks.
An initial checker false positive is preserved; separately frozen continuation
uses only unused stages/no -E rerun. No repository-native integration or full
link/regression credit. Next rank: review private proposal and source-partition
nine remaining dependencies; never interpret this packaging proof as model
speedup or serving qualification. See`V4_HELPER_RESULTS.md`.

Private review now blocks integration on missing fixture oracle/gate and
scratch consumer helper prerequisite; resident object codegen remains open.
Nine dependencies partition6 hybrid/1 head-cache/1 indexer/1 engine. Cheapest
next discriminator is unchanged HEAD_CACHE object closure: recorded ST supplies
all3 direct project calls, no predicted export collision. One compile+nm/45s
plan frozen only; no full link or I/O proof. Helper accessor re-testing ranks
below this decision-changing unchanged-unit test.

HEAD_CACHE object hypothesis confirmed by one unchanged-source compile/nm:
five project exports, three project dependencies already supplied by ST,
no collisions. Recomputed union now eight original names; no full link or
I/O/regression proof. Preserve the new object instead of recompiling by habit.
Next low-cost source design is the engine-config pointer accessor, with
six hybrid state names and opaque indexer separately gated. Runtime/default
NO_CHANGE, helper integration blockers and G5 HOLD remain.

Engine-config accessor trial is now frozen, not executed: unchanged body,
real header layout and production RUNTIME ownership, plus private one-symbol
helper. Actual baseline/candidate RUNTIME object comparisons are required
instead of inferring codegen from preprocessing. No Make/header/layout edits;
private fixture never enters rule-derived inventory. Eight measured names
remain; six hybrid and opaque indexer are separately gated, not combined
replicates or assumed closed. See`V4_ENGINE_CONFIG_QUALIFICATION.md`.

Private engine-config trial passes actual owner object comparisons and718
CPU checks; helper exactly1 export/0 undefineds, full25 owner undefined names
unchanged. Object union now7 (6 hybrid-state + opaque indexer), not full link.
No Make/native integration; layer-specific blockers remain. Next rank is
shared hybrid selector/cache/counter ownership design, with exact feature
branches/process semantics, not copied statics or repeated accessor tests.
See`V4_ENGINE_CONFIG_RESULTS.md`.

Hybrid scope now pins a complete4-function/6-object group, not six missing
names in isolation. Cached atoi decisions, auto setter/private state, skip/
bandwidth companions and GPU/dual branches are inseparable ownership proof.
Bounded private full-rank branch/fresh-process/separate-observer trial frozen
only; no native run or state reset. Seven measured names remain, opaque indexer
tracked separately; no indexer-only closure until actual future qualification.
See`V4_HYBRID_STATE_QUALIFICATION.md`.

Private hybrid trial now passes actual owner tables/all69 undefined names,
four-cell visibility and24 fresh-process/10,416 cache/auto/shared-storage
checks. Only opaque indexer remains in original project-symbol union; this is
not full-link success. Next cheapest decision is source scope of real indexer
layout and snapshot aliases, comparing whole-unit reuse against a safe shared
accessor. No copied layout, repeated prior qualification or inference gain.
Private prototypes stay unintegrated; all original G5 gaps remain.

Indexer source now shows10 live vs7 snapshot fields and an aliased snapshot
accessor; shared prefix does not prove ABI/type compatibility. Prefer unchanged
INDEXER object to a risky layout split. Six lexical calls suggest one known
COMPRESSOR companion; freeze max2 compile/nm with measured-dependency admission,
not open provider sweep. No native command yet, one measured name remains.
No snapshot/layout rewrite or inferred empty/full-link result.
See`V4_INDEXER_SCOPE.md`.

Indexer compile/nm succeeds but frozen export prediction fails: set_count,
like reserve, is Vulkan-only, so11 not12 actual exports. Stop before companion
admission. Saved evidence shows six compressor needs within whitelist, no
collision, but candidate remains unqualified; no empty/full-link claim.
Cheapest next step is guard-corrected unused-stage plan using the existing
sealed object/nm, never rebuilding to erase the negative. G5 HOLD.

Guard-corrected distinct admission now qualifies only unused COMPRESSOR:
8 strong project exports, saved INDEXER reused with0 compile/nm replay,
original failed oracle receipt unchanged. Project-symbol union is empty;
actual link and CRT/OpenMP resolution unproven. Cheapest next discriminator
is a frozen exact-object A-original/B-provider link-only experiment using one
shared test object, not provider rebuilds or full regression. No native
integration/model gain/G5 promotion follows.

Exact-object matched link plan now frozen:616 original inputs checked,18
original+6 provider objects sealed, one shared test source compile/nm and at
most2 links/125s. A exact expected11-name failure gates B; no provider rebuild,
native run or full-regression. Both actual link outcomes still predictions.
Original negatives, integration blockers and G5 HOLD retained.

Exact matched links now measured: A original18 reproduces exact11-name failure,
B adds6 sealed providers and links AMD64 PE successfully, same shared test
object.4.447s executor, no provider rebuild or native execution. This narrows
actual private static-link uncertainty, not runtime/numerics/snapshot ABI or
repository integration. Next inspect runtime side effects/fixture prerequisites
before freezing bounded private execution; no runtime command released yet.
Prior negatives and all remaining G5 gaps preserved.
