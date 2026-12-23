# Unchanged HEAD_CACHE object closure: pass, not full-link qualification

**Five project exports; all three project dependencies covered by sealed ST.
Eight original names remain in the object-symbol union. G5 HOLD.**

Frozen `CASCADE-V4-HEAD-CLOSURE-001` executed once:

- New private unchanged-source/header copy;616 original input seals,
  18 retained object seals and5 qualified helper-artifact seals verified.
- Exactly one compile with captured Windows/LTO=0 child-Make flags:
  exit0, timeout=false,1.03s.
- Exactly one `nm -g -P`: exit0, timeout=false,0.03s.
- Executor wall **4.37s**, including input/copy/hash checks. Nested command
  times are not added again; this is engineering cost, not inference timing.

Actual project definitions:

```text
coli_st_read_at_engine
coli_v4_head_cache_bytes
coli_v4_head_cache_data
coli_v4_head_cache_load
coli_v4_head_cache_probe
```

Actual project undefined names:

```text
coli_st_find
coli_st_read_at
coli_st_tensor_shard
```

The recorded sealed `COLI_V4_UNIT_ST.o` supplies each dependency. No project
export collides with retained objects or the qualified private helper.
`snprintf`/allocation/memory library dependencies remain explicitly **not
link-verified**. Object and depfile SHA256, complete nm output, commands,
logs and owned-job closure are retained in
`V4-head-cache-closure-results.json`. All copied inputs and original objects
remain unchanged.

## Recomputed union, not an executed link

Combining recorded retained object symbols, the qualified helper symbols and
this measured object leaves:

```text
coli_v4_engine_config
coli_v4_gpu_resident_first
coli_v4_hot_split_on
coli_v4_hybrid_enabled
coli_v4_indexer_compressed_values
g_v4_hyb_cpu_n
g_v4_hyb_gpu_n
g_v4_hyb_upload_n
```

No link, native run, head-cache read/allocation/failure-path test, GPU work,
source integration or full-regression retry occurred. This gives **zero**
native-regression inventory execution credit and does not establish head-cache
I/O/lifecycle correctness. Helper fixture/scratch wiring and resident-codegen
integration blockers stay open; previous negative receipts are not waived.

Next: use the exact eight-name boundary to scope the engine-view and hybrid/
indexer ownership work before another bounded test. Prefer this preserved
unchanged object over rebuilding it without an identity-specific reason.
Partial G3, cross-model transfer, original Python negatives and disabled
recipient API/tools/cancellation/default/rollback remain open. No promotion,
installation, inferred speedup or convergence credit.

Successor [engine-config scope/freeze](V4_ENGINE_CONFIG_QUALIFICATION.md)
defines the next accessor-only qualification without executing it. Reuse this
sealed HEAD_CACHE object; eight-name measured union remains the current result.
