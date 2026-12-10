# C30e E1 clean-host recovery — bounded campaign complete

**Disposition: six new arms valid, two CPU prefill arms imported after
independent revalidation. E1 remains unqualified. Stop for independent review.**

## Authority and unchanged implementation

Independent review authorized one recovery after the user rebooted the host:
retain the corrected relaxed pressure-aware contract even if strict numerical
admission passes; conditionally reuse the two qualified CPU prefill arms from
`recovery-20261209-v1`; launch only two fresh Metal prefill arms followed by
four cold end192 arms; stop at the first mandatory failure.

No supervisor, observer, parser, inference source, numerical threshold or bound
binary was changed. The unmodified supervisor's existing frozen-policy path
was used: the new private ledger was explicitly initialized with the approved
relaxed contract and its current source digest. **Strict was not selected.**
Evidence-only one-off preparation/launch scripts are retained outside the
checkout and hash-bound in the private driver record.

## Clean host and identities

The observed boot record is `Thu Dec 10 01:41:13 2026`
(`kern.boottime.sec=1796847073`). The initial read-only check observed:

- memory indicator 83%, swap 0 MiB, sampled pressure level 1 (NORMAL);
- no stale experimental processes;
- available native dispatch observer, independently initialized as NORMAL;
- affirmative cancellation, callback-lifetime fence and cleanup verification.

The preparation record additionally contains the bounded stable-admission
samples, native observations and cleanup. Candidate CPU/Metal SHA-256 values,
the frozen prefix, snapshot directory, **actual GGUF content**, corpus,
tokenizer-verifier source and full token-ID file all revalidate.
The deterministic P2 seed, offset and exact 193 IDs were checked without
regeneration or model-output selection. Snapshot digest remains
`0c6e0b701d788296a36aa911a202e4ada1575f6eeb6bd9c2ce40bb865f2c2b93`;
prefix digest remains
`107c632290582e986813b332b1b18b68321a6b4bbd5fcea5dbb1d1bdc2e91821`.

An initial **offline evidence-reader diagnostic** misinterpreted the existing
token-ID JSON's count header as a token. Its refusal record is retained.
The frozen independent verifier already documents `actual=raw[1:]` and checks
the count. Correcting only this one-off reader made the original seed/offset
and prefix checks pass; no input, supervisor, observer, threshold or target
was changed or launched to overcome that diagnostic.

## CPU evidence revalidation and import

Both original CPU capture files revalidate completely, with exact digest
`5bb30234e0750f842a01fe5d2913490a5b9fb3d00cdcbe2b5a13a17f6eca66cc`.
Their original terminal ledger/verdict hashes, execution JSON and observation
bindings match; current execution reparse reproduces the original verdicts.

The exact executed supervisor, observer and policy source versions were
reconstructed **only as evidence**, and their byte hashes match the retained
per-arm provenance and original final-launch binding:

| Executed component | SHA-256 |
|---|---|
| Supervisor | `b51e37b9e2e490347d23d3d405b7420c41845339bc41b5d970fa863f0fd9a045` |
| Observer | `b8efb58f5aec7571bbe71a03ed1cad4b6935e917e48fd98f4b523296ef40384c` |
| Resource policy | `60e56dbb72b91d14c5e60ec70ff9185e2617da560d037cf334487678d7a8a5ab` |

Every recorded CPU resource sample was replayed under both that exact
historical policy and the current frozen implementation: decisions and
returned state match, with no stop. All sampled levels and native pressure
observations are NORMAL; availability is affirmative; no missing-input or
unsupported-level case is exercised. Owned-group and admission/execution
observer cleanup are affirmatively verified. Original CPU minimum memory
indicators are 53% and 50%; swap remains 2,627.6875 MiB in both histories.

The actual gates match the current relaxed contract in every parameter,
with the same dynamic measured-baseline ceiling formula. The old enforced
ceiling was 2,927.6875 MiB, and the clean-host ceiling is 2,900 MiB because
its measured baseline is zero; **this is the unchanged policy formula, not
a profile switch or threshold adjustment**.

The fresh ledger imports the two original CPU run IDs and verdict hashes,
with explicit source campaign/ledger/manifest and revalidation provenance.
No historical verdict or artifact was rewritten. No CPU prefill was repeated.

## New campaign and results

Private evidence root:
`/Users/creemac/colibri/c30e-e1-evidence/target-matrix-20261209-synthetic-p2-v1/cleanhost-20261210-v1`.

The full relaxed contract is frozen before launch, including NORMAL admission,
five-second sustained WARN, latched CRITICAL, free indicator admission ≥30%
and execution ≥20%, swap admission ≤4,320 MiB, growth ≤300 MiB,
`min(4620, max(2900, measured_baseline + 300))` absolute execution ceiling,
120-second timeout, and existing stability/cleanup/ownership requirements.
Each launch independently rechecks admission, process isolation, fresh
storage/capture paths, candidate and input identities. There was no retry.
All four prefill verdicts were valid before the first end192 arm.

| New arm | Verdict | Minimum indicator | Peak swap | Whole-capture SHA-256 |
|---|---|---:|---:|---|
| Metal prefill64 r1 | valid | 31% | 0 MiB | `49437e7b84719d031907497864b977b6b6e624354285b3f9e2e63dfb778b054e` |
| Metal prefill64 r2 | valid; exact repeat | 32% | 0 MiB | `49437e7b84719d031907497864b977b6b6e624354285b3f9e2e63dfb778b054e` |
| CPU end192 r1 | valid | 59% | 0 MiB | `cec9af043cfa7ff5e05c8dd50b0bf1e2060eda8b3f0a885e720d3100264b65bb` |
| CPU end192 r2 | valid; exact repeat | 63% | 0 MiB | `cec9af043cfa7ff5e05c8dd50b0bf1e2060eda8b3f0a885e720d3100264b65bb` |
| Metal end192 r1 | valid | 36% | 0 MiB | `93348e921ae0c7a6457b177c2c2918c3c1a50661e7ab1efc3f1ff496cfb32553` |
| Metal end192 r2 | valid; exact repeat | 36% | 0 MiB | `93348e921ae0c7a6457b177c2c2918c3c1a50661e7ab1efc3f1ff496cfb32553` |

All new arms exit 0, with no monitor stop, timeout, signal or owned survivor.
Execution accounting and capture validators qualify each arm; exact repeats
are enforced by the existing runner. All observer cleanup records affirm
cancellation, callback lifetime and completed cleanup.

Metal prefill r1 briefly samples WARN (level 2), with a retained completed
interval of **499,827,000 ns (~0.50 s)**. All other new arms sample only NORMAL.
There is no delivered dispatch transition and no CRITICAL observation.
The sampled WARN is retained and evaluated, not bypassed. No interval reaches
the unchanged five-second limit. These are observations, not proof of why
the rebooted host behaved differently; no inference defect or pressure cause
is diagnosed.

## Shared 64-position KV comparison

After the entire end192 group qualified, the offline comparison validated
each complete source capture and compared the exact logical K/V payloads
for positions `[0,64)`: all ten attention layers, both heads, K and V,
256 lanes per f16 row. **All four within-backend comparisons pass exactly**
(CPU/Metal × r1/r2), each covering 2,560 records.
CPU comparisons use the explicitly imported CPU prefill captures.
No CPU-versus-Metal equivalence claim or new tolerance is introduced.
An additional offline audit independently streams the binary record headers
and payloads, reproduces all four matches with canonical K/V digests, repeats
all six fresh capture validations, and verifies every committed artifact
binding plus the unchanged historical files and supervision sources.

## Preservation and termination

Both previous aborted campaigns, their ledgers and original lock state,
captures and other retained files were hashed before preparation and match
after completion. The new ledger contains eight valid entries (two imports,
six launches), is not aborted, and has no active lock.
Supervision sources are byte-identical to the prelaunch binding.
The immediate post-campaign check reports no stale experimental process,
75% memory indicator, NORMAL sampled pressure and zero swap.

[Machine-readable recovery binding](C30E_E1_CLEANHOST_20261210.json) pins
the private preparation, revalidation, launch, results, timeline and ledger
records. The two older failed campaigns remain failed; this new evidence
does not retrospectively promote their Metal observations.

**Execution is complete and stopped for independent review.** No further
recovery cycle, observer development, inference change/rebuild, repeated v5,
cache work, service startup, E2 or C31 was performed or authorized.
These bounded execution, repeatability and KV results do not dispose of the
other outstanding native mathematical/state/safety obligations.
**E1 remains unqualified.**
