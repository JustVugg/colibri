# C30e E1 preparation helpers (one-off, retained for provenance)

These `c30e_e1_prep_*.py` scripts were used to produce and reconcile the
2026-12-08 private evidence records for the accepted model-free qualification
capture fixture, the supervised runner controls and the gated engine build.
They are **not** general-purpose qualification tools and are not authorization
to launch a target. Paths and run IDs from that session are intentionally
hardcoded so the exact commands and evidence layout remain reproducible.

| Script | Role |
|---|---|
| `c30e_e1_prep_qual_evidence_arm.py` | Model-free offline-validator evidence arm: exclusive creation, preflight, two distinct captures, altered-logit comparison |
| `c30e_e1_prep_qual_harness.py` | Monitored execution of the accepted unittest plus the offline-validator arm through `c30e_e1_memory.run_monitored` |
| `c30e_e1_prep_qual_summary.py` | Finalize a fixture manifest from retained logs without re-running anything |
| `c30e_e1_prep_preserve_fixture_evidence.py` | Copy the fixture evidence into the durable private repository and reconcile manifest, logs and hashes |
| `c30e_e1_prep_runner_control_specs.py` | Generate bounded model-free control specs for the supervised runner |
| `c30e_e1_prep_summarize_runner_controls.py` | Summarize runner control results and workspace preservation checks |
| `c30e_e1_prep_target_specs.py` | Generate the 12 proposed v3 target specs (no launch) with distinct captures, second-repeat compare, campaign IDs, qpack-correct Metal profile and checkpoint reachability in the index. The runner derives execution evidence from its own log. |
| `c30e_e1_prep_campaign_control_specs.py` | Generate distinct model-free campaign abort/ownership control specs |
| `c30e_e1_prep_summarize_campaign_controls.py` | Summarize campaign ledger, abort propagation and single-arm ownership checks |

The archived fixture run completed both monitored arms cleanly; the original
harness hit a summary-only ordering error afterwards, so its manifest was
finalized with `c30e_e1_prep_qual_summary.py`. The versioned harness here moves
the final readings before the checks; no experiment process or result is
changed by that correction. See
`docs/experiments/C30E_E1_TARGET_EXECUTION_PREPARATION.md` for the accepted
results and remaining approval decisions.
