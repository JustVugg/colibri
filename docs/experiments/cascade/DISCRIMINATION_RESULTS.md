# Failure-only matched baseline discrimination

**G5 remains HOLD. Original regression negatives are unchanged.**

Frozen plan: `discrimination-plan.json`; no full-suite or performance rerun.
Original baseline bytes match the prior snapshot hashes. Corrected snapshots
match raw Git blobs, including the release template byte-digest fixtures.

| Source | Configuration | testsRun | Pass events | Failures | Errors | Failed subtests |
|---|---|---:|---:|---:|---:|---:|
| baseline | original | 8 | 0 | 4 | 9 | 3 |
| retained | corrected | 16 | 12 | 1 | 2 | 3 |
| baseline | corrected | 16 | 13 | 1 | 1 | 3 |

All prior negative IDs reproduced on original baseline: True.
Corrected baseline/retained status signatures agree: False.

All original negative IDs reproduce without radix, but corrected cells are not fully concordant; platform/environment/teardown gaps remain. No full regression claim or old failure-to-pass relabelling is justified.

## Resolved prerequisites and counterexamples

- Both canonical release-template byte gates now pass on both sources. The
  original CRLF failures remain recorded separately.
- Explicit pinned `CC` enables all five previously missing-compiler fixture
  classes on both sources, rather than skipping them.
- The setup start/status/stop assertion passes on both corrected sources after
  removing the forced Vulkan environment setting.
- Removing `OMP_NUM_THREADS` alone was insufficient: both sources still fail
  three OMP subtests (`None != '6'`). The retained
  `COLI_NO_OMP_TUNE=1` suppresses launcher defaults at `c/coli:598`. This is a
  counterexample to the initial sufficient-fix prediction, not a successful gate.
- The image-path assertion still fails on both sources.
- Server teardown errors vary by method: two in retained versus one in baseline.
  This pair is not concordant; neither source nor radix causation is established.
  No retry was launched to obtain a clean pair.

## Remaining corrected-retained negatives

- `test_cli_output.OmpThreadsForEveryEngineTest.test_other_engines_get_physical_cores (arch='inkling')`: subtest_failure
- `test_cli_output.OmpThreadsForEveryEngineTest.test_other_engines_get_physical_cores (arch='kimi')`: subtest_failure
- `test_cli_output.OmpThreadsForEveryEngineTest.test_other_engines_get_physical_cores (arch='olmoe')`: subtest_failure
- `test_qwen_image_cli.LauncherTest.test_need_model_wants_the_processor_tokenizer`: failure
- `test_setup_flow.ServerControl.test_a_taken_port_moves_to_the_next_free_one`: error
- `test_setup_flow.ServerControl.test_finish_keeps_config_when_the_port_does_not_change`: error

## Limits

- Corrected snapshot/environment is a different configuration, not a timing replicate
- Tests are boundary/fixture checks, not forward-state or actual-model API/tool/cancel qualification
- No assertion, production source or expected hash changed
- Any unmatched negative remains unresolved; no automatic retry
- Required generated Qwen oracle/seed/dump and full configured suite remain pending

Total cost 76.77s, three CPU cells, zero GPU/model starts.
Private logs/tracebacks remain content-hashed in `discrimination-results.json`.
