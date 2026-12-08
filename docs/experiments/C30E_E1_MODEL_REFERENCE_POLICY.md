# C30e E1 — proposed independent model-reference and numerical acceptance policy

**Status: proposal for independent architectural review.** No model-level
numerical bound or reference has been approved. Every numeric/state verdict is
therefore **blocked** until a named verifier signs the items in §6. This policy
does not qualify a target arm, require cross-backend byte identity, relax the
existing operation gates, or invent tolerance to accommodate the historical
2/30 top-choice disagreement. The
[master](C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md) governs safety and authority;
the [ordinary handoff](C30E_E1_ORDINARY_READINESS.md) defines the scope.

## 1. Reference and pre-registration contract

Two distinct reference artifacts must not be conflated:

- A **selected-operation mathematical oracle** reconstructs actual packed IQ2
  codes/scales and high-precision references for named operations. It validates
  operation-level arithmetic only and supports the mathematical row of §2. It
  is **not** a full-model reference and cannot supply full logits, routing,
  live state or token decisions.
- The **full-model independent reference `R`** is a separately reviewed CPU
  implementation with a hash-bound source/object/report identity, distinct from
  the test binary's own CPU result. It is required for the numerical, decision
  and live-state rows of §2.

Before any target result, freeze and sign: tokenizer, weight and snapshot
identities, exact input IDs from the reviewed prefix, seed, context and
thread/FMA settings, f16 logical-KV semantics, the checkpoint list
(`end = 8, 9, 38`), capture shape, and the bound-derivation report of §3.
Bounds are computed from `R` and its reconstruction, **never** from observed
CPU-versus-Metal differences. Retrofitting a bound after measurement fails that
row.

## 2. Five separate verdicts

| Class | Question | Pass condition | Failure / blocked condition |
|---|---|---|---|
| **Mathematical correctness** | Is each named arithmetic operation correct on the recorded packed inputs? | Selected-operation integer/high-precision double oracle on actual codes/scales; existing per-case IQ2 integer `max_norm ≤ 1e-5`, f32 `≤ 0.01`, byte-identical batch-one, and the sole approved 256×1 exception unchanged; each backend judged separately. This row does **not** substitute for the full-model reference | Any new kernel tolerance, transfer of IQ2 limits to other operations, missing selected-operation oracle, or unexplained full-model divergence |
| **Pinned repeatability** | Does one pinned arm repeat byte-exactly? | Two same-build/config/shape executions per arm and checkpoint with **zero** mismatches in full capture (all headers/payloads) and committed tokens; runner `--compare` enforces whole-file SHA-256 equality of two distinct captures | Any mismatch fails the advertised byte-reproducibility claim; never converted into a tolerance |
| **Matched-input numerical comparison** | Do full logits match `R` at the same checkpoints? | Finite full logits for every predictor row; per-logit and normalized error within the pre-registered, reference-derived bound of §3 | Non-finite or missing logits, bound not signed before run, or bound chosen to fit historical disagreement |
| **Discrete decisions** | Are routing and token decisions exactly correct? | Selected expert IDs and their order at every routed layer/row, token IDs, positions, accepted order and sampling metadata equal `R` **exactly** for both arms independently | Any mismatch is a fail; when each logit is bounded independently by `B_logit`, a top-1/top-2 margin in `R` not greater than `2·B_logit` makes that checkpoint `unresolved`, not a pass |
| **Live-state integrity** | Is all live state present and correct? | Complete logical live K and V rows (f16) and every DeltaNet rec/conv cell; exact 18-field shape and record count; within-arm byte identity across repeats; cross-arm/state values within pre-registered state bounds from §4; no allocated-capacity, hash or sparse slice substituted | Missing/non-finite/truncated record, coverage mismatch, or cross-arm byte identity demanded as a pass criterion |

## 3. Logit bound derivation — no invented slack

For each frozen checkpoint, run `R` twice under its own pinned settings and
measure `D_ref = max_v |R1[v] − R2[v]|` over the full vocabulary. Independently
reconstruct the selected packed operations in high precision and obtain a
reviewer-signed propagation bound `Q` for the same codes, scales, reduction
order and f16 KV semantics. Pre-register:

- per-logit bound `B_logit = max(2·D_ref, Q)`; if `R` is bit-deterministic
  (`D_ref = 0`), use `Q` plus the documented reference float32 accumulation
  rounding bound, with no free margin;
- normalized bound `B_norm = B_logit / (max_v |R[v]| + 1e-12)`;
- aggregate check on mean and maximum normalized error, derived from the same
  `B_logit`, not a separate fitted constant;
- rank-margin rule: because each of the two logits is bounded independently by
  `B_logit`, their difference is bounded by `2·B_logit`; a decision row is a
  sufficient pass only if `R`'s top-1 margin is **greater than `2·B_logit`**.
  A margin equal to or below `2·B_logit` is `unresolved` and needs a reviewer
  disposition, not a fitted tolerance.

The historical 2/30 cross-backend top-choice disagreement is evidence against
an unqualified strict interchangeability claim. It is recorded, **not** used to
raise `B_logit`. If a reviewer wishes to approve a different model-level policy,
its reference, budget, margins, state/continuation and discrete-decision rules
must be justified and signed **before** new measurements; absent that, these
verdicts stay `blocked`.

## 4. State bound derivation

Apply the §3 method cell-by-cell to live K/V and DeltaNet rec/conv arrays:
`B_state = max(2·D_ref_state, Q_state)` from two reference runs and the signed
high-precision reconstruction of the same state cells, per layer/position.
Compare CPU-to-`R` and Metal-to-`R` independently. Cross-backend state
differences are reported as E1 evidence; byte identity across CPU and Metal is
**not** a pass criterion. Cold/reuse continuation agreement is judged against
`R` only if a separately approved reuse procedure exists (currently
uncovered).

## 5. Cross-backend scope

Pinned CPU and Metal-requested arms are independently compared with `R`; each
must satisfy its own declared mathematical, numerical, decision and state
rows. Cross-backend output/state comparisons remain an E1 evidence obligation,
but strict cross-backend interchangeability is **not** presumed or required by
this policy. Dynamic CPU↔Metal alternation remains deferred, and preserving the
normal speculation safety gate is unconditional. A `METAL=0` binary, flag-only
arm, silent CPU fallback, missing terminal/consumer or excluded entry cannot
pass the Metal arm.

## 6. Exact decisions required before any target run

1. Name the independent verifier; bind the full-model reference implementation
   and separately bind the selected-operation oracle, with hash/source/object
   identities and reports.
2. Sign the frozen prefix/checkpoint list and capture-shape manifest.
3. Sign `D_ref`, `Q`, `B_logit`, `B_norm`, aggregate rule and the sufficient
   rank-margin rule `margin > 2·B_logit` before measurement.
4. Sign per-cell `D_ref_state`, `Q_state`, `B_state` and continuation semantics.
5. Decide the disposition of the known 2/30 top-choice disagreement and whether
   strict cross-backend model equivalence remains mandatory; if mandatory and
   unresolved, E1 remains blocked.
6. Decide controlled Metal verify separately; normal Metal lookup/MTP refusal
   remains in force either way.

**Disposition: policy proposed; no tolerance approved; E1 unqualified. Stop for
independent architectural review.**
