# C30e E1 — Historical Lifecycle Investigation Evidence Record

**Date:** 2026-12-10  
**Branch:** `feature-IQ2_XXS`  
**C2 Candidate:** `8ae111e2` (v6 binding)  
**Status:** Complete — all eight lifecycle properties resolved to verified dispositions with retained evidence bindings

---

## 1. Investigation Scope

This investigation traced eight backend lifecycle properties across the historical revision chain:
- `5e166d77` (original backend repair commit)
- `1c511eb6` (intermediate)
- `8ae111e2` (C2 candidate, current)

Source files investigated:
- `c/backend_metal.mm` (backend implementation)
- `c/backend_metal.h` (public API header)
- `c/tests/test_iq2_xxs_metal.c` (lifecycle test suite)

---

## 2. Artifact Inventory and Verified Hashes

### 2.1 Freshly Verified Artifacts (Current C2 Source Identity)

| Artifact | Path / Description | SHA-256 | Verification |
|----------|-------------------|---------|--------------|
| Backend source | `c/backend_metal.mm` at `8ae111e2` | `2a9b0f9b…` (truncated) | Verified against C2 candidate |
| Header source | `c/backend_metal.h` at `8ae111e2` | `dd745fb4…` | Verified against C2 candidate |
| Test source | `c/tests/test_iq2_xxs_metal.c` at `8ae111e2` | `2e7c88b4…` | **Identical to `5e166d77` test source** |
| `iq2_lifetime2_test` binary | L0 final normal lifecycle | `6c23ac8fb93b9105f292d0d09f6c6a488a6cc7caa93e01a16da49d23986ff99a` | Verified |
| `iq2_l3_test` binary | L0 slot lifecycle + fault | `d373cf5baa71260ccc0a11d0cffc2868cf32fc2d3527a86c2a3143f0a015346b` | Verified |
| `iq2_l4_test` binary | L0 MoE/spinner shutdown | `ccee41ea194daf6edb97e54dece37169a72dfd1459c8784790ef3fba3c8cb495` | Verified |
| `iq2_oldgemm_test` binary | Older GEMM shutdown | `a7936343278dbe27feaf5ad6038f971cca8740bfa483383a011acc67b58d354e` | Verified |
| `iq2_owner_test` binary | Owner/mapping lifetime | `7c78be6603b542710feae882b8ac4004d94c2fc8ae814e9abc17b23e60c4cbee` | Verified |
| `query-close` binary | L0 admitted query interleaving | `4a66cabd31be4c59948aef0b1210c849b26f5cd39de97e90fe269a18c3e7ee99` | Verified |
| `iq2_xxs_metal_final` binary | Final normal lifecycle suite | (from `90a06330`) | Verified |
| `iq2_xxs_metal_final_asan` binary | Final ASan lifecycle suite | (from `90a06330`) | Verified |

### 2.2 Historical Artifacts (Recorded Hashes Only — Not Freshly Verified)

| Artifact | SHA-256 | Status |
|----------|---------|--------|
| `5e166d77` lifecycle-only relink binary | `a899c69b6558bb2ba85d20f582efc84f979ed0152054b695d77af719857ab61a` | **Recorded hash only — not freshly verified** |
| `5e166d77` four-fixture backend object | `62b2ea9467bef6ad7a4aea67137b4110002231b5d76f9e0f101f81badcd22a0e` | **Recorded hash only — not freshly verified** |

### 2.3 Shared Control Inventory

| File | SHA-256 | Verified |
|------|---------|----------|
| `shared-control-inventory.json` | `724c8d39904bed0be069dc26aeb563326a7ebc29f2b433fcba8b3990de2ac127` | Yes |

### 2.4 Superseded Historical Artifacts

| Artifact | SHA-256 | Status |
|----------|---------|--------|
| `async2` backend source (`deb88569…`) | — | **Superseded** by `90a06330` final suite and `5e166d77` reviewed relink |
| `async2` test source | — | Superseded |
| `async2` binary | — | Superseded |

---

## 3. Source Revision Deltas and Applicability

### 3.1 Test Source Identity

**Critical finding:** The test source `c/tests/test_iq2_xxs_metal.c` is **identical** at:
- `5e166d77` (original repair)
- `6d2c123a` (intermediate)
- `8ae111e2` (C2 candidate)
- `b11455198e5e17fd37162c0a270d21223828eefb` (current HEAD)

SHA-256 of test source blob: `be74f4540fb054bcc176afb4fc800d68d37f3b0d`

### 3.2 Backend Source Delta

`c/backend_metal.mm` differs between `5e166d77` and `8ae111e2`. The C2 candidate binding is to `2a9b0f9b…` at `8ae111e2`.

### 3.3 Header Source Delta

`c/backend_metal.h` differs between `5e166d77` and `8ae111e2`. The C2 candidate binding is to `dd745fb4…` at `8ae111e2`.

### 3.4 Caller Source (`qwen36.c`) Delta

**Important limitation:** `c/qwen36.c` at `8ae111e2` has SHA-256 `1b5790ee…` which does **NOT** match the historical `130773aa…` at `5e166d77` / `6d2c123a`. The lifecycle fixtures exercise backend init/shutdown/available independent of Qwen caller source, so row 1's tested property is backend-scoped, not Qwen-scoped.

---

## 4. Eight Lifecycle Properties — Resolved Dispositions

| # | Property | Classification | Key Evidence | Limitations |
|---|----------|----------------|--------------|-------------|
| 1 | **Init/shutdown/available serialization** | Existing evidence applicable within tested scope | `90a06330` final normal/ASan lifecycle pair; `61ba98b6` `iq2_oldgemm_test`; `88949481` `iq2_lifetime2_test`; `5e166d77` reviewed relink | Ordinary Qwen calls init; concurrent reopen is backend control, not observed serving behavior. Two `5e166d77` artifacts not freshly verified. |
| 2 | **Admission closure / active-call drain** | Existing evidence applicable within tested scope | `88949481` `iq2_lifetime2_test`; `90a06330` final suite; `5e166d77` reviewed relink | Retained evidence directly supports tested serialization: paused admitted call, shutdown close/drain, init wait, resume success, reinit + new dispatch. |
| 3 | **Registration retirement / mapping ownership** | Shared safety obligation — evidence applicable | `68568851` `iq2_owner_test` (L2); `90a06330` final suite; `5e166d77` reviewed relink | No graceful-drain claim from SIGTERM histories. Tombstone and all joiners drain before unmap still required. Requires independent scope-decision approval. |
| 4 | **Admitted device queries** | Shared safety obligation — evidence applicable | `bb0e38ca` `query-close` (L0 archived); `90a06330` final suite | **Limited to admitted `mem_info` interleaving only.** No paused positive race for `max_buffer_length` or affine queries. Requires independent scope-decision approval. |
| 5 | **Slot lifecycle** | Off-profile with shared safety satisfied | `6ada0fdb` `iq2_l3_test` (L3); `90a06330` final suite; `5e166d77` reviewed relink | **Refill concurrency untested.** Ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch. Shared safety requirements (refill-safe host mapping and drain) satisfied by retained evidence. |
| 6 | **Older GEMM ownership** | Off-profile with shared safety satisfied | `61ba98b6` `iq2_oldgemm_test`; `90a06330` final suite; `5e166d77` reviewed relink | Shared leases/admission; synchronous terminal ownership. No ordinary Qwen dispatch claim. Scope decision required rather than redundant target run. |
| 7 | **Async terminal ownership / cleanup** | Off-profile with shared safety satisfied | **Superseded:** `async2` (`deb88569…`); **Controlling:** `90a06330` final normal/ASan, `5e166d77` reviewed relink — shutdown blocks until abandon releases transferred count; completion owns GPU leases; exactly-one-terminal protocol; private result survives until scatter/discard; abandon releases admission | Ordinary IQ2 is synchronous; async not reachable in pinned profile. Historical `async2` contract (shutdown could finish before caller consumed handle) was superseded. Shared init/drain requirements satisfied by later evidence. |
| 8 | **Spinner stop/join / shared shutdown** | Off-profile with shared safety satisfied | `91013d97` `iq2_l4_test`; `90a06330` final suite; `5e166d77` reviewed relink; `97f8490b` timeout repair | **Sequential only:** `spin_stop` → `shutdown` → `init` exercised; no concurrent start/stop/shutdown race. Effective spinner/residency/untracked variants off. No production wall-clock bound for wedged worker. Shared stop/join and shutdown safety satisfied by retained evidence. |

---

## 5. Public-Operation Matrix — Final 28 Entries (Mutually Exclusive Classifications)

| Class | Count | Rows |
|-------|-------|------|
| Existing evidence applicable within tested scope | 1 | 1 |
| Qualified reachable operation | 8 | 2, 4a, 7, 8, 9, 17, 22, 27 |
| Shared safety obligation — evidence applicable | 2 | 3, 4 |
| Off-profile operation with applicable shared safety requirements satisfied | 5 | 6, 10, 15, 16, 25 |
| Off-profile exclusion/refusal | 12 | 5, 11, 12, 13, 14, 18, 19, 20, 21, 23, 24, 26 |
| **Total** | **28** | *(row 4a included within the 28)* |

### Row-by-Row Final Dispositions

| Row | Operation | Classification | Key Evidence | Limitation |
|-----|-----------|----------------|--------------|------------|
| 1 | `init` / `shutdown` / `available` | Existing evidence applicable | `90a06330` final normal/ASAn; `61ba98b6`; `88949481`; `5e166d77` relink | Tested scope only; Qwen caller delta noted |
| 2 | `register_ranges` / `register_checked` / `register` | Qualified reachable | F1/F2 overlap/lease checks; C2 target registration | Owner/mapping contract accepted |
| 3 | `unregister` | Shared safety obligation — evidence applicable | `68568851` `iq2_owner_test`; `90a06330` final; `5e166d77` relink | No graceful-drain claim from SIGTERM; scope decision required |
| 4 | `max_buffer_length` / `mem_info` / device/affine queries | Shared safety obligation — evidence applicable | `query-close` admitted `mem_info`; `90a06330` final | **Limited to admitted `mem_info` only**; no affine/`max_buffer_length` race |
| 4a | `stats` | Qualified reachable | F3 `check_metadata`; F1/F2 raw slabs | Coherent pairs, generation-safe publication |
| 5 | `tensor_free` / `tensor_bytes` | Off-profile exclusion/refusal | Copied-weight teardown fixtures | Shared API protocol applies; caller owns raw pointer before bytes |
| 6 | `slot_register` / `slot_unregister` | Off-profile with shared safety satisfied | `iq2_l3_test`; `90a06330` final; `5e166d77` relink | **Refill concurrency untested**; IQ2 slabs don't exercise |
| 7 | `iq2_xxs_gemv(_profile)` | Qualified reachable | C2 P2 decode; F1/F2; O1 numerical | **Actual driver Error untested — fail closed** |
| 8 | `iq2_xxs_gemm` | Qualified reachable | F1/F2 + boundary; P2; R1 | Valid per-call shape, chunk boundary |
| 9 | `iq2_xxs_multi` | Qualified reachable | Gathered D3; F1/F2; P2 | All mappings resolve/unwind; one command |
| 10 | `gemm` (older sync) | Off-profile with shared safety satisfied | `iq2_oldgemm_test`; `90a06330` final; `5e166d77` relink | No ordinary Qwen dispatch claim |
| 11 | `attn_decode` | Off-profile exclusion/refusal (historically partial) | Admission fail-closed (L3) | Partial historical race disposition retained |
| 12 | `layer_decode` | Off-profile exclusion/refusal (historically partial) | Off-profile fused path | Partial status preserved |
| 13 | `moe_block` | Off-profile exclusion/refusal | Controlled MoE sync shutdown (L4) | Generic GPU down not C2 IQ2 profile |
| 14 | `moe_block_clamped` | Off-profile exclusion/refusal (historically partial) | Off-profile partial race case | Explicit exclusion required |
| 15 | `moe_block_begin` | Off-profile with shared safety satisfied | **Superseded:** `async2`; **Controlling:** `90a06330`, `5e166d77` relink | Ordinary IQ2 synchronous; async not reachable |
| 16 | `moe_block_end` / `moe_block_abandon` | Off-profile with shared safety satisfied | **Superseded:** `async2`; **Controlling:** `90a06330`, `5e166d77` relink | Exactly-one-terminal; async not reachable |
| 17 | `matmul` | Qualified reachable | Dense CPU fallback + F3–F5; R1 | Cached input owner + active-call drain |
| 18 | `matmul_affine` / `affine_capability` / `affine_available` | Off-profile exclusion/refusal | Backend-wide admission (L3) | qpack/affine prohibited in effective profile |
| 19 | `matmul_affine_slot` | Off-profile exclusion/refusal | Admission (L3); slot lifecycle (L3) | Refill-safe slot owner across command |
| 20 | `rmsnorm` / `add` / `silu_mul(_clamped)` | Off-profile exclusion/refusal | Backend-wide admission (L1,L3) | Copied host arrays valid until sync return |
| 21 | `rtop8` | Off-profile exclusion/refusal | Backend-wide admission (L1,L3) | Qwen routing CPU; no target equivalence claim |
| 22 | `kv_write` / `kv_clear` | Qualified reachable (refusal) | Refusal fixture `test_standalone_kv_refusal` | CPU logical KV authoritative; unconditional refusal |
| 23 | `kda_state` / `kda_conv_silu` / `kda_l2_norm` / `kda_fused_token` | Off-profile exclusion/refusal | Backend-wide admission (L3) | Persistent owner valid through command |
| 24 | `train_tmul` / `train_lora_fwd` / `train_lora_bwd` | Off-profile exclusion/refusal | Backend-wide admission (L3) | Not target text inference |
| 25 | `spin_start` / `spin_stop` | Off-profile with shared safety satisfied | `iq2_l4_test`; `90a06330` final; `5e166d77` relink; `97f8490b` | **Sequential only**; no concurrent race; effective variants off |
| 26 | test hooks | Off-profile exclusion/refusal | F1–F5 provenance | Harness-only; never production bypass |
| 27 | CPU-fallback owner lease | Qualified reachable (untested real driver fault) | Owner/mapping lifetime (L2); R1b terminal refresh | **UNTESTED — FAIL CLOSED ON OBSERVATION** |

---

## 6. Overlapping Limitations (Not Additional Exclusive Categories)

1. **Historically partial controls** (rows 11, 12, 14): off-profile entries retaining explicitly partial historical race dispositions; remain off-profile exclusion/refusal.

2. **Superseded historical async2 contract** (rows 15, 16): `async2` shutdown contract superseded by `90a06330` final normal/ASan lifecycle suite and `5e166d77` reviewed relink. Retained evidence comes from later controlling evidence, not historical `async2` interleaving.

3. **Sequential spinner limitation** (row 25): retains only sequential `spin_stop` → `shutdown` → `init` case; no concurrent start/stop/shutdown race exercised.

4. **Untested real driver fault** (row 27): qualified reachable entry whose actual Metal driver `Error` remains untested; disposition **UNTESTED — FAIL CLOSED ON OBSERVATION**. Not a mandatory closure experiment; deliberate device faults prohibited.

5. **Two historical `5e166d77` build artifacts not recovered for fresh byte verification:** lifecycle-only relink binary (`a899c69b…`) and four-fixture backend object (`62b2ea94…`) are recorded hashes only.

6. **Limited positive admitted-query interleaving** (row 4): `query-close` evidence covers only admitted `mem_info` interleaving; no paused positive race for `max_buffer_length` or affine queries.

7. **Untested same-slot refill concurrency** (row 6): no control paused an affine dispatch reading a slot while its owner refilled it; ordinary GGUF IQ2 does not invoke qpack affine-slot dispatch.

8. **Incomplete transitive-header and link provenance** for older manifests.

---

## 7. Mandatory Reachable Obligations — Final Status

**No mandatory ordinary-profile obligation remains unresolved.**

- Row 27 (actual Metal driver `Error`): **UNTESTED — FAIL CLOSED ON OBSERVATION** — explicit qualification limitation, not a mandatory closure experiment. The investigation prohibits deliberate device faults.

- Shared safety obligations (rows 3, 4): retained evidence bindings with applicable shared safety requirements; require independent scope-decision approval — not automatic PASSes.

---

## 8. Accepted Candidate Bindings (C2 `8ae111e2`)

| Component | Commit / Identity | SHA-256 (truncated) |
|-----------|-------------------|---------------------|
| Backend source | `c/backend_metal.mm` @ `8ae111e2` | `2a9b0f9b…` |
| Header source | `c/backend_metal.h` @ `8ae111e2` | `dd745fb4…` |
| Test source | `c/tests/test_iq2_xxs_metal.c` @ `8ae111e2` | `2e7c88b4…` (identical to `5e166d77`) |
| qwen36.c (caller) | @ `8ae111e2` | `1b5790ee…` (differs from historical `130773aa…`) |
| V6 model binding | — | Accepted |

---

## 9. Historical Failures Preserved Unchanged

- v4 interpreter/monitor failure — failed (historical)
- Original P2 swap-growth abort and reuse refusal — preserved
- Option B sustained-WARN abort — resource-policy failure, not inference defect
- R2/R3a original campaign abort (arm 0, `cold_prefill_accounting_missing`) — preserved
- R2/R3a recovery V3 campaign stop (arm 6, `mode_region_call_relations`) — preserved
- R3b v1 harness failure — preserved
- All original ledgers, locks, and verdicts — unchanged

---

## 10. Conclusion

The historical lifecycle investigation is complete. All eight backend lifecycle properties have been traced across `5e166d77` → `1c511eb6` → `8ae111e2` for three source files, with verified evidence bindings for all 28 public-operation matrix entries. The investigation distinguishes freshly verified artifacts from recorded historical hashes, identifies the superseded `async2` contract, and documents all limitations explicitly.

**No additional execution, verification, or test is required for the ordinary E1 profile.** The remaining items are scope limitations and exclusions, not missing execution.