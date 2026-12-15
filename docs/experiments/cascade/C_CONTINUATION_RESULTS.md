# Identity-gated C-cache continuation

**G5 remains HOLD; no earlier unsuccessful receipt is waived.**

Native source `e434b69acad4cd134ef80a06f5825fec24ef9e25`, driver `bea89aecbe7565d0b43c1884f12a87a67890d345`.
Complete=False; build complete=False; error={'type': 'AssertionError', 'message': 'C build HOLD, no retry'}.
Inventory:295 raw / 291 unique entries.
Executed:0 unique paths; statuses:{'pass': 0, 'failed': 0, 'zero_exit_with_skip_text_not_full_pass_credit': 0}.
Duplicate aliases:{'tests/test_v4_hybrid_policy.exe': 2, 'tests/test_k3_fill_budget.exe': 2, 'tests/test_v4_gpu_devices.exe': 2, 'tests/test_v4_bank_pair.exe': 2}.

Verified cache:135; native files:666.
Only the explained OLMOE shared-object/test refresh was allowed, with
pre-refresh bytes/hashes preserved. No blanket -B or timestamp manipulation.
Other sealed binaries unchanged:None.

`None` above means the stopped driver did not reach its post-build check,
not that other artifacts changed. The separate read-only audit below verifies
the134 unrefreshed binaries after failure.

## Native failures

The **build** fails at the `tests/test_deepseek_v4.exe` link after497.76s
(total499.18s), with11 distinct undefined names. There is no native test
failure/pass result because execution never starts.

Read-only corrected audit `C-continuation-build-failure-audit-v2.json` maps
all11 undefined names to `COLI_V4_UNIT_LAYER_RESIDENT`, `COLI_V4_UNIT_HEAD_CACHE`,
`COLI_V4_UNIT_BLOCK_HYBRID`, `COLI_V4_UNIT_INDEXER` and `COLI_V4_UNIT_RUNTIME`,
none present in the actual link command. V1 is retained: its hand-labelled
map incorrectly attributed three hybrid functions to EXPERT_STORE_AUTO.
V2 derives and records actual source guard lines; this corrects analysis,
not the runtime/build result.
The V4 source, unit lists, child Makefile and focused parent link block match
integration base. This supports a pre-existing wiring hypothesis, **not a
matched baseline reproduction or a validated repair**. The map is not a
transitive object-symbol closure; no guessed stub, disabled backend,
extra units or retry was applied.
The observed configuration is Windows/LTO=0; this does not establish failure
of the baseline's default or other LTO/link configurations.

Post-failure audit confirms only the approved cached OLMOE binary changed and
all three preserved pre-refresh artifacts match their prior hashes.
There are276 available unique native entries afterward; availability is not
build completion, executable validation or passed coverage.


## Remaining

- Native success applies to the exact source/build/artifact scope, not missing dependencies/backends
- Duplicate aliases are not extra tests/independent replicates; zero exit with skip text is not full passed coverage
- Original Python Make/Vulkan negatives remain unresolved despite focused non-reproduction
- Actual-recipient audit remains disabled until remaining evidence is evaluated and separately released
- Partial G3, other-model transfer, unknown CUDA backend source revision and reviewed integration remain open

Continuation wall 499.18s, zero GPU jobs.
Full per-binary logs/hashes/skip text are indexed in `C-cache-continuation-results-v2.json`.
Do not add these functional-regression timings to inference speedups.
