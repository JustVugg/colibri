# C30E E1 runtime preflight

Run `python3 c/tools/c30e_e1_preflight.py --binary /path/to/isolated/binary
--evidence-dir /path/to/existing/directory`. It emits one JSON object with
schema `c30e-e1-preflight-v1`, per-check boolean `ok` and diagnostic `detail`,
and a top-level `ready`. Exit 0 means ready; exit 1 means blocked; argument
errors exit 2. No target model is opened, loaded, or executed.

This is a **blocking scaffold**, not an E1 approval or a runtime test. It
checks the executable's filesystem shape and that it is outside `c/`, and
probes evidence-directory write/read capability. Neither check authenticates
the binary or guarantees isolation, evidence retention, disk capacity, or
future writes. It does not execute the candidate. It creates and removes an
anonymous temporary file in the supplied evidence directory.
The binary check also rejects hard links to the two known frozen executables;
it still does not authenticate a copy, prevent races, or prove isolation.

All other gates intentionally fail: there is currently no trusted integration
that binds a reproducible isolated build to the exact source and binary; checks
the actual model identity and effective runtime configuration; observes
registration and completed dispatch with comprehensive accounting; verifies
memory headroom and service isolation; captures runtime evidence; or runs the
controlled numerical and model-state comparisons. User-provided flags, paths,
manifests, and logs alone cannot prove these observations. Integrating those
dependencies requires defining and reviewing their provenance and trust
boundary; until then even an apparently valid binary and writable directory
cannot pass. This tool does not authorize E1 execution or E2.

For a runtime qualification attempt, supply `--manifest path/to/v2.json`.
The v2 manifest must use `schema: c30e-e1-preflight-v2`, link exact source,
binary, target model and model-config paths with SHA-256 values, and include
independent evidence paths/hashes plus `passed: true` for effective
configuration, registration/dispatch, memory/service safety, evidence capture,
numerical comparison, KV/DeltaNet state and speculative rollback. The manifest
is fail-closed; a missing field, hash mismatch or unpassed runtime section
blocks readiness. It is not authorization to load the target or interrupt a
service.
