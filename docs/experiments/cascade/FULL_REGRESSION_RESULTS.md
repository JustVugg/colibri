# Fresh full configured Windows CPU regression

**G5 remains HOLD; no historical negative or skip is waived.**

Source `e434b69acad4cd134ef80a06f5825fec24ef9e25`; canonical archive, pinned generated Qwen fixtures,
explicit GCC/Make/shell/Windows platform, DORY_CPU_SAMPLE_RADIX=1.
The original sanitized-OS dry-run failure is preserved; corrected admission
keeps all 295 configured native test entries.

## Native suite

Build complete: False. Executed 0/295; execution complete: False.
Status counts: {'pass': 0, 'failed': 0, 'zero_exit_with_skip_text_not_full_pass_credit': 0}.
Zero exit with skip text is recorded separately, not full passed coverage.

## Python suite

Native prerequisites complete: True.
Discovery complete: True; testsRun=3925.
Status events: {'pass': 3221, 'skip': 711, 'failure': 3, 'error': 6, 'subtest_failure': 3, 'expected_failure': 0, 'unexpected_success': 0}.
Skip classes: {'binary_unavailable': 208, 'platform_or_backend_scope': 116, 'fixture_or_model_unavailable': 220, 'unresolved_skip': 75, 'dependency_unavailable': 91, 'known_capability_not_passed': 1}.
Required78 methods not passed: [].
Class-level status events and failed subtests are not additive unique-test counts.

## Negative events

- `test_makefile_deps.GeneratedDepsWiringTest.test_every_generated_rule_compiles_one_unit_in_every_build_flavour (flavour='CUDA=1')`: subtest_failure
- `test_makefile_deps.GeneratedDepsWiringTest.test_every_generated_rule_compiles_one_unit_in_every_build_flavour (flavour='VK=1')`: subtest_failure
- `test_makefile_deps.GeneratedDepsWiringTest.test_every_generated_rule_compiles_one_unit_in_every_build_flavour (flavour='XDNA=1')`: subtest_failure
- `test_makefile_deps.GeneratedDepsWiringTest.test_every_generated_rule_compiles_one_unit_with_mmd`: failure
- `test_makefile_deps.GeneratedDepsWiringTest.test_no_generated_rule_lists_headers_by_hand`: failure
- `test_makefile_vk_obj.MakefileVkObjTest.test_the_scan_is_not_vacuous`: failure
- `test_qwen36_prefix_store.Qwen36PrefixStoreTest.test_budget_too_small_keeps_nothing`: error
- `test_qwen36_prefix_store.Qwen36PrefixStoreTest.test_first_conversation_comes_back`: error
- `test_qwen36_prefix_store.Qwen36PrefixStoreTest.test_new_conversation_on_the_same_system_prompt`: error
- `test_qwen36_prefix_store.Qwen36PrefixStoreTest.test_read_out_reads_everything`: error
- `test_qwen36_prefix_store.Qwen36PrefixStoreTest.test_store_off`: error
- `test_qwen36_prefix_store.Qwen36PrefixStoreTest.test_two_slots_the_other_slot`: error

Private logs/tracebacks remain content-hashed; full per-test/skip ledger is in
`full-regression-results.json`. No automatic retries or baseline attribution.

## Remaining scope

### Narrow follow-up and retained counterexamples

- The full C build reached its600s cap. Windows Job closure returned exit0,
  but `timed_out=true` correctly blocked C execution; no C test passed credit
  is assigned. Post-run inventory finds135/295 configured entries available
  with depfiles. These include artifacts available after Python prerequisites,
  not reconstructed build progress at timeout. They are hash-indexed for a
  separately frozen cache-preserving continuation, not automatically reused.
- One Python failure names Cascade's two manual `qwen36_sample.h` Make
  prerequisites. Existing policy requires compiler-generated dependencies.
  `dependency-repair-plan.json` removes only those redundant prerequisites.
  `dependency-repair-results.json` passes the unchanged policy test and verifies
  for both targets: fresh `.d` includes the sampler header, `make -q` returns0
  when current and1 after a hypothetical header update. Cost5.40s. The original
  full-suite failure remains unchanged and full-suite success is not inferred.
- Six prefix-store errors show a tokenizer declaring320 pieces with special
  token300 against the128-vocabulary fixture (`token id300 out of range0..127`).
  This is a recorded fixture-geometry incompatibility. Do not alter the model's
  vocabulary or expected cache semantics to force a pass; provision a separately
  pinned fixture appropriate for that existing contract before retesting it.
- The remaining Make command-inspection failures concern
  `test_olmoe_segment_real`; the Vulkan scan reports that `colibri` cannot be
  preprocessed in itsVK=1 configuration. These are not attributed to radix
  without further source/configuration discrimination.

Original negatives and all711 skip events retain IDs and reason hashes.

- Every failed/unbuilt/skipped configuration remains explicit; no suite-completion or source-causation inference from process exit alone
- Optional missing dependency/fixture/backend skips are not executed proof
- Actual-recipient HTTP/tool/cancellation and artifact/default-selector/rollback qualification not launched by this CPU plan
- Partial G3, other-model transfer, unknown CUDA backend source revision and reviewed integration remain open

Campaign wall: 1178.56s; GPU jobs0. Installed runtime/models unchanged.
