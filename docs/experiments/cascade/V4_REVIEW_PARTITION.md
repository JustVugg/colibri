# Helper review and nine-dependency partition

**Private helper proof retained; integration HOLD. No new native commands.**

The qualified private patch was reviewed against actual Make consumers,
the rule-derived inventory and recorded scope—not assumed ready to integrate.

## Review findings

1. **Integration blocker:** the new C fixture references original-body
   `reference_layer_gpu*` symbols, but the proposal provides no normal Make
   gate/reference-object producer. `c/Makefile:538–551` registers rules, not
   arbitrary source files: the fixture is **not automatically a regression
   gate**, nor does its presence alone establish a suite failure. Keep it
   private or supply a complete standalone oracle rule before integration.
2. **Integration blocker:** the helper was added to shared `V4_TEST_LINK_OBJS`,
   also consumed by `dsv4-route-scratch-test`; that target's child-Make
   request does not build it. First-use wiring needs a stand-in test and
   prerequisite correction. This is source evidence, not an executed CUDA/
   scratch-link failure.
3. **Qualification boundary:** header inclusion moves before the resident
   reference-alias declarations. Preprocessed exports/accessor tokens match;
   resident object/engine compilation was not done. Retain that gap before
   integration; do not invalidate or overextend the two-accessor CPU result.

No repair or integration is made in this review.

## Exact partition: 6 + 1 + 1 + 1

| Group / original unit | Original unresolved names | Important boundary |
|---|---|---|
| Hybrid state / BLOCK_HYBRID | `coli_v4_hybrid_enabled`, `coli_v4_hot_split_on`, `coli_v4_gpu_resident_first`, `g_v4_hyb_cpu_n`, `g_v4_hyb_gpu_n`, `g_v4_hyb_upload_n` | Cached environment decisions, auto setter/state, GPU_TIER/dual-loader branches and **single** shared counter ownership; no copied-static shim |
| Head cache / HEAD_CACHE | `coli_v4_head_cache_load` | Real allocation/read/error/replacement semantics; whole unchanged unit may already close against retained ST |
| Indexer view / INDEXER | `coli_v4_indexer_compressed_values` | Opaque private layout and separate macro-renamed snapshot copy; no guessed layout/type punning |
| Engine view / RUNTIME | `coli_v4_engine_config` | Tiny null-safe pointer accessor, but whole RUNTIME pulls engine/store lifecycle; any extraction needs independent ownership proof |

`V4-remaining-partition.json` contains complete function bodies, definition
lines, data declarations and disjoint coverage of the **nine original names**.
These are not nine new measured failures after a full link: no full link ran.

## Ranked smallest discriminator

1. **Unchanged HEAD_CACHE object-only closure**: no source repair; the original
   sealed ST object defines all three direct project dependencies:
   `coli_st_find`, `coli_st_tensor_shard`, `coli_st_read_at`. Its five predicted
   exports do not collide with recorded retained/helper definitions.
2. Engine-config accessor split: small body but a new packaging change.
3. Hybrid shared selector/counter unit: more names, but process-state and branch
   semantics require a larger qualified block.
4. Indexer accessor: private layout/alias coupling must first be designed.

NO_CHANGE stays the runtime/default choice. Throughput gain is not estimated
for these engineering gates; their value is reducing qualification uncertainty
per cost, not inference acceleration.

## Frozen next test — not executed

`CASCADE-V4-HEAD-CLOSURE-001` in `V4-head-cache-closure-plan.json`:

- New private sealed copy; one unchanged HEAD_CACHE compilation using actual
  original Windows/LTO=0 child-Make flags, then one `nm -g -P` inspection.
- Exact five project exports and exactly three project undefineds, covered by
  sealed ST; no duplicate or new unresolved project symbol.
- Recompute original unresolved union with qualified private helper and this
  object. Expected eight remaining names is a **prediction**, not link success.
- Caps: one compiler, one compile/30s, one nm/5s,45s total, no retries.
  **Zero preprocessing, links, native runs, GPU or full-regression attempts.**
- Any mismatch/timeout/identity drift means HOLD, not more providers or a retry.

This cannot qualify head-cache I/O/lifecycle behavior, native regression,
other-model transfer, G3 or actual-recipient APIs/tools/cancellation/default/
rollback. G5 remains HOLD. Prior negative receipts and private helper proof
are preserved unchanged.

Successor: [unchanged HEAD_CACHE result](V4_HEAD_CACHE_RESULTS.md) confirms the
predicted object closure with one compile/one nm. The recomputed union leaves
eight original names; no actual link, I/O test or integration occurred.
