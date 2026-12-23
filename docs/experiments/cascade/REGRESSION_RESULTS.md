# Configured CPU regression block

**G5 remains HOLD. No model or GPU qualification is implied.**

Source `4eb227b872e01225b1ea9c4fb9293201bf279505`; private immutable archive; wall 556.28s.
Windows kill-on-close jobs bound all owned subprocess trees.
No dependency installation, automatic retry or installed-file change.

## Native checks

| Step | Exit | Timeout |
|---|---:|---|
| test_qwen36_sample-build | 0 | False |
| test_qwen36_sample-None | 0 | False |
| test_qwen36_sample-1 | 0 | False |
| test_qwen36_sample-other | 0 | False |
| test_qwen36_sample_radix-build | 0 | False |
| test_qwen36_sample_radix-None | 0 | False |
| test_qwen36_sample_radix-1 | 0 | False |
| test_qwen36_sample_radix-other | 0 | False |
| test_qwen36_prefill_control-build | 0 | False |
| test_qwen36_prefill_control-1 | 0 | False |
| test_qwen36_serve_framing-build | 0 | False |
| test_qwen36_serve_framing-1 | 0 | False |
| test_qwen36_json_escape-build | 0 | False |
| test_qwen36_json_escape-1 | 0 | False |
| test_qwen36_eos-build | 0 | False |
| test_qwen36_eos-1 | 0 | False |
| python-discovery | 1 | False |

## Python discovery

{"pass": 3131, "skip": 787, "failure": 4, "error": 9, "subtest_failure": 3, "expected_failure": 0, "unexpected_success": 0}

Individual test IDs/statuses and raw-detail hashes are in `regression-summary.json`.
Full tracebacks/output stay private with content hashes. Missing fixtures/skips
are not passes. Failures need baseline discrimination before any causal attribution.

These are **status events**, not an additive count of unique tests: class-level
skip/error events and failed subtests are recorded separately from the standard
runner's `testsRun=3906`.

## Read-only negative triage

`regression-triage.json` preserves all 16 negative status events:

- Three OMP subtests conflict with the runner's forced two-thread environment.
- Five setup-class errors cannot find `CC`/`cc`; explicit C builds used pinned GCC,
  but discovery was not given `CC`.
- Two template byte-digest assertions fail. The archived fixtures contain CRLF;
  LF-normalized digests exactly match both integration-base blobs and expected
  release hashes. The failed byte-identity gates remain failed, not waived.
- One image-CLI assertion expects forward slashes in a Windows-path exception.
- Setup-flow records one forced-Vulkan-environment mismatch and four Windows
  log-file teardown errors. Owned Job trees were closed after discovery.

This static inspection does not prove every failure reproduces on baseline.
There was no corrected rerun, no production fix, and no failure-to-pass relabelling.

## Outstanding scope

- full Make C suite
- mandatory generated model sampling/seed/dump/forward-state and live cancellation checks
- actual-model API/tool/cancellation qualification
- other-model held-out coverage
- reviewed integration and backend source provenance
