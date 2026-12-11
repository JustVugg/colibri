# Matched private link closure PASS — no native execution

`CASCADE-V4-EXACT-OBJECT-LINK-002` executed once under its frozen125s cap.
**A reproduced the exact eleven-name failure; B linked successfully.**
No provider rebuild, source/Make/layout change, native test or full-regression
retry occurred. The original failures and frozen plan remain unchanged.

| Step | Exit | Timeout | Owned job closed | Command wall |
|---|---:|---|---|---:|
| Shared unchanged test compilation |0|false|true|1.286s|
| One test-object nm inspection |0|false|true|0.032s|
| A-original18 objects |1|false|true|0.107s|
| B-original18+six providers |0|false|true|0.101s|

Total executor wall **4.447s**, including identity/copy/checkpoint work;
command durations are nested, not added again. Development/calendar time is
excluded. No inference timing or gain measured.

## Matched evidence

- Both links use the **same unchanged test-object hash**, original18 object
  copies, captured final-host flags, static libraries, environment and cwd.
  B adds exactly six sealed providers and changes only the output path.
- Saved symbol-table replay plus COFF external-symbol parsing checks strong
  ownership without rerunning provider nm. COMDAT sections are distinguished
  from ordinary strong definitions. Fresh test nm introduces no additional
  uncovered project names or project export collision.
- A exits1 with exactly engine_config, gpu_resident_first, head_cache_load,
  hot_split_on, hybrid_enabled, indexer_compressed_values, layer_gpu,
  layer_gpu_set and g_v4_hyb_cpu_n/gpu_n/upload_n (all with their original
  `coli_v4_` or `g_v4_` prefixes). Duplicate diagnostics earn no extra count.
- B exits0, empty diagnostic output, nonempty AMD64 PE output inspected as
  bytes—not executed. Actual static library/CRT resolution succeeds **for this
  exact private test link**, beyond the earlier project-only union claim.
- Independent read-only summary verifies both log bytes/hashes, B PE/hash,
  shared object/depfile, all24 object originals/copies, all616 original input
  copies/cache files, every frozen evidence seal and selected tool/archive seals.

Raw commands, environment, complete output, stages and artifact hashes:
`V4-exact-object-link-results.json`.
Independent checks: `V4-exact-object-link-summary.json`.
Portable evidence/parser tests: `test_v4_exact_link_execution.py`.

## Boundaries and next decision

Native regression inventory execution credit remains **0**. Link PASS is not
runtime correctness, numerical/cache/snapshot ABI proof, repository-native
integration, model transfer, installation or G5 completion.

Earlier helper fixture Make gate, scratch prerequisite, resident-owner codegen,
Python negatives, partial G3, cross-model and actual-recipient
API/tools/cancellation/default/rollback gaps remain. Parent owns integration
and GPU admission. No defaults, installed artifacts or model state changed.

Next smallest discriminator: inspect this harness's runtime side effects and
fixture prerequisites, then freeze one bounded private executable test only
if supported. **No runtime command is released by this link evidence**;
no engine/server start, integration or full-regression retry. G5 HOLD.
