# C30e E0 — capability matrix and implementation map

**Status:** E0 **complete (static only)** — 2026-12-03. This document is the
Phase E0 deliverable of
`C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md:356-365`. It is submitted for the
E0 **review gate** before any E1 development. **No build, compile, test, run,
profiling capture, service operation or configuration change was performed.**
The only actions taken were read-only source, binary-metadata, SDK-header,
GGUF-header and artifact inspection. Authorization for anything beyond this
Markdown is requested in §9.

**Revision 2 (this file):** corrects the working assumption that all routed
experts are IQ2_XXS. A read-only parse of the GGUF tensor table (§1.4) shows
only gate+up on layers 0-38 are IQ2; every down projection is IQ3_XXS/IQ4_XS/
Q3_K, and layer 39/MTP are IQ2_S/Q2_K. This changes the capability matrix, the
E1 scope (gate/up only), and the command-buffer count. §1.4 records the exact
tensor map and the evidence method.

Notation: **[V]** verified by reading the cited source/artifact; **[I]**
inferred from verified structure; **[U]** declared by the SDK but **not**
verified on this device at runtime (an E1/E3 obligation).

**E0 requirement coverage**

| spec requirement (`C30E…:356-365`) | section |
|---|---|
| event insertion points → symbols and line ranges, 19-region preserving | §5, Appendix A |
| build guards, fallback reasons, IQ2 shapes, actual Metal call sites | §2, §3, §1.4 |
| SDK declarations vs runtime device capability | §1.5, §1.5.1 |
| trace ID / clock / overflow / privacy contract | §6 |
| offline validator design | §8 |
| implementation map + capability matrix, no compile/run | whole doc, §9.3 |

---

## 0. Executive summary (what the review must decide)

1. **Neither the production engine nor the C30d side engine contains any
   Metal code.** `c/qwen36` (sha `be461e0d…`) and `c/qwen36.c30d` (sha
   `f98b16a1…`) were built with `METAL=0`: no `coli_metal` symbols and no
   Metal framework linkage. Setting `COLI_METAL_IQ2_XXS=1` on either binary is
   a silent no-op. **[V]**
2. **For this checkpoint, the IQ2 Metal path has no reachable dispatch even in
   a `METAL=1` build with default settings.** The routed experts are
   zero-copy `mmap` views by default (`Q36_GQ_ZC` defaults on) and are never
   registered with the backend; the IQ2 MoE call sites pass `tensor=NULL`, so
   the backend refuses to copy and returns 0 for safe CPU fallback. Dense
   trunk tensors are not IQ2, so the only `tensor`-carrying call site
   (`matmul_d`, `qwen36.c:2557-2563`) is also not exercised. **[V]**
3. **The experts are not uniformly IQ2.** Only gate+up on layers 0-38 are
   `IQ2_XXS` (5.03 GiB). Every down projection is `IQ3_XXS`/`IQ4_XS`/`Q3_K`;
   layer 39 gate/up is `IQ2_S` and the MTP block is `Q2_K`. The IQ2 kernel
   therefore covers at most ~53% of expert weight bytes, and the down
   projection can never use it (§1.4). **[V]**
4. The native IQ2 Metal kernel is a **single-row GEMV**. All multi-row work
   (speculative verify and prefill) is CPU today; verify even runs a *mixed*
   dispatch when an expert happens to receive exactly one row. **[V]**
5. The batched/asynchronous GPU MoE path that does exist
   (`coli_metal_moe_block*`) accepts only `fmt ∈ {1,2,4,5,6}` and is never
   called by `qwen36.c`. It has no IQ2 coverage. **[V]**
6. Therefore the headline C30e requirement — *positively prove a device
   dispatch/completion for claimed GPU results* — **cannot pass today**. That
   is a legitimate E0 finding, not a fallback: E1 must first create a
   reachable, registered IQ2 path (and multi-row support), and E3 must prove
   it. If it cannot be made reachable at acceptable cost, C30e must report a
   negative/unsupported GPU finding before investing in intensive GPU
   surveillance, exactly as the specification permits. **[V]**

The proposed E1 work is deliberately small: expert-weight registration for
zero-copy slabs, a batched IQ2 GEMV for `S>1` (gate/up only), and a fused
gate+up command buffer. Down stays CPU by construction. Everything remains
behind new opt-in gates with CPU fallback and the original baselines
preserved. Details in §7.

---

## 1. Provenance and identity of this inventory

### 1.1 Checkout and frozen C30d identities

| item | value | handling |
|---|---|---|
| working tree HEAD | `7d544c113bc1c01c95ca2ed36f3f6650b44dce32` (`docs C30`) | docs-only commit on top of C30d |
| C30d checkpoint | `8ac2b3c5125ecf236208904258ba9d7f5e9dd2b7` | preserved; no source drift |
| `c/qwen36.c` | `d16224b3d8f7c0c846c7993f67450ed400a3314c4ddb653adf514d330b462370` | matches C30d r2 |
| `c/ggml_quants.h` | `0359b3380af82a823e0995f57f24941df9c10d3956276c1df4b08abe87ce0097` | matches C30d r2 |
| `c/backend_metal.h` | `0cb96e4a1567418e5a927e847a08c23164d00b2639e1c98700a13241664d9555` | pre-development baseline |
| `c/backend_metal.mm` | `92f9b1849da2d8d55b4063c318c98080ee280681e36e74f3fae3c7f86461e283` | pre-development baseline |
| `c/tools/serve_observer.py` | `c0f9eb5e59b031d283d8737fb0de9613597bf2affac5585223d683ef518bee7f` | passive observer baseline |
| production engine `c/qwen36` | `be461e0dd59d530870e62095a35e6560e9aa71b982adc9a6e05bacd024792b91` | never overwrite |
| C30d side engine `c/qwen36.c30d` | `f98b16a1c8cf10e67991c728f4cfab4e4942cf63947f53f00dabb129e8903c26` | preserve |
| build config `c/.build-config` | `METAL=0`, `VK=0`, `CUDA=0` | explains the binary finding |

All values were recomputed with `shasum -a 256`; source hashes are unchanged
from `C30D_BASELINE_AND_QUALIFICATION.md:68-72`. **[V]**

### 1.2 Binary capability (metadata only, no execution)

| binary | Metal framework linked | `coli_metal*` symbols | verdict |
|---|---|---:|---|
| `c/qwen36` | no (`otool -L`: libSystem, libomp, Accelerate) | 0 | `METAL=0` |
| `c/qwen36.c30d` | no | 0 | `METAL=0` |
| `c/backend_metal.o` | object only, not linked | present | unused |

`strings -a c/qwen36 | grep "native IQ2_XXS Metal"` returns 0 hits. This is
the strongest possible confirmation that `COLI_METAL_IQ2_XXS` cannot be
inferred from an environment dump. **[V]**

### 1.3 Model and hardware scope (observed, to be recorded per run)

From `/Users/creemac/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri/config.json`:

| field | value |
|---|---|
| arch | `qwen3_5_moe_text` / `Qwen3_5MoeForCausalLM` |
| hidden `D` | 2048 |
| layers | 40 (30 `linear_attention` DeltaNet + 10 `full_attention`) |
| attention | 16 q heads, 2 KV heads, head_dim 256 |
| experts | 256, top-k 8, `moe_intermediate_size` 512 |
| routed expert shapes | gate/up `[in=2048, out=512, 256]`, down `[in=512, out=2048, 256]` |
| routed expert formats | **heterogeneous** (see §1.4), not uniform IQ2 |
| trunk dense types | Q4_K / Q5_K / Q6_K (not IQ2) |
| vocab / lm_head | 248320, Q4_K (converted to int8 by default) |

C30d's qualification gate already asserts the same invariants
(`c30d_preflight.py:159-170`). Hardware is recorded, never assumed: Apple M4,
4P+6E, 6 OpenMP workers, 10 GPU cores, 16 GB unified memory. Physical P/E and
GPU-core residency remain **unavailable** without external profiler support.

### 1.4 Routed-expert tensor formats (static GGUF header read)

**This is the single most important correction to the working assumption.**
The routed experts are **not uniformly IQ2_XXS**. Parsing the GGUF tensor
table (header and tensor directory only; file opened read-only, no tensor
payload read, no model load, no execution) gives 41 expert-bearing blocks and
these formats:

| block(s) | role | gate | up | down |
|---|---|---|---|---|
| 0-33, 35-37 | trunk | `IQ2_XXS` | `IQ2_XXS` | `IQ3_XXS` |
| 34, 38 | trunk | `IQ2_XXS` | `IQ2_XXS` | `IQ4_XS` |
| 39 | trunk (last) | `IQ2_S` | `IQ2_S` | `IQ4_XS` |
| 40 | MTP / next-token | `Q2_K` | `Q2_K` | `Q3_K` |

Consequences **[V]**:

- **No `ffn_down_exps` tensor in the file is IQ2_XXS.** The down projection
  is `IQ3_XXS` (37 layers), `IQ4_XS` (3) or `Q3_K` (1). The IQ2 GEMV kernel
  can never answer it, no matter where a Metal call site is placed.
- `IQ2_XXS` occurs exactly 78 times: gate+up for 39 of the 41 blocks
  (layers 0-38). 39 × 2 = 78. Layer 39 is `IQ2_S`; the MTP block is `Q2_K`.
- The decode branches require IQ2 per matrix: `metal_gu` needs `hg` and `hu`
  to be `GQ_IQ2_XXS` (`qwen36.c:6540`) and `metal_down` needs `hd` to be
  `GQ_IQ2_XXS` (`qwen36.c:6590`). The latter is **always false** for this
  checkpoint (dead down branch); the former is only true on layers 0-38.
- The existing `moe_gq_decode` down branch
  (`if (gx->hd==GQ_IQ2_XXS …)`, `qwen36.c:6590-6602`) is unreachable for
  this checkpoint even in a fully working `METAL=1` build.

Byte accounting (per-expert payload) **[V]**:

| matrix | format | bytes/expert | 256 experts/layer |
|---|---|---:|---:|
| gate | IQ2_XXS | 264 KiB | 66.0 MiB |
| up | IQ2_XXS | 264 KiB | 66.0 MiB |
| down | IQ3_XXS | 392 KiB | 98.0 MiB |
| **total** | | **≈920 KiB** | **≈230 MiB** |

Over the 41 blocks: **5.03 GiB is IQ2 gate/up** (the only bytes any IQ2 Metal
kernel can touch) and **≈4.0 GiB is down** in formats the IQ2 kernel cannot
read. A gate/up-only Metal capability therefore covers at most **~53%** of
routed-expert weight bytes and, by MAC count, roughly two-thirds of routed
expert arithmetic; the down projection stays CPU by construction. **[V]** for
bytes; **[I]** for the MAC share.

Registration alignment **[V]**: GGUF `general.alignment = 32`; expert tensor
offsets are `32`-byte aligned but **not** 16 KiB aligned (observed offsets
mod 16384: 8192, 0, 8960, 768, …), while `coli_metal_register` requires a
16 KiB-aligned base **and** length (`backend_metal.mm:1172-1177`). Therefore
E1's registration step cannot register each tensor exactly; it must register a
page-aligned superset (or the shard mapping). This is a design constraint, not
a detail (see §7.2 D1).

### 1.5 SDK declarations (static)

SDK inspected: `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`.

| declaration | header:line | status on this device |
|---|---|---|
| `MTLCommandBuffer.status`, `…StatusCompleted` | `MTLCommandBuffer.h:34-61,357-360` | declared; runtime [U] |
| `GPUStartTime` / `GPUEndTime` | `MTLCommandBuffer.h:286-294` | declared; values only valid after completion [U] |
| `MTLDevice.counterSets` | `MTLDevice.h:1155-1158` | declared; per-device set unknown [U] |
| `newCounterSampleBufferWithDescriptor:` | `MTLDevice.h:1169` | declared; creation/sampling points unknown [U] |
| `sampleTimestamps:gpuTimestamp:` | `MTLDevice.h:1179-1184` | declared; paired-clock availability/overhead unknown [U] |
| `sampleCountersInBuffer:atSampleIndex:withBarrier:` | `MTLComputeCommandEncoder.h:346`, `MTLCommandBuffer.h` family | declared; sampling point support unknown [U] |
| `MTLCommonCounterSetTimestamp/Statistic`, `MTLCounterSampleBuffer` | `MTLCounters.h:64-219` | declared; counter names/validity unknown [U] |

This confirms only that the SDK declares the API. It is **not** evidence that
this M4, OS build, command boundary or counter set supports it. E3 must
enumerate and record `unavailable` rather than zero.

#### 1.5.1 Runtime capability enumeration (planned, not executed)

E0 is forbidden to run anything, so runtime device capability is **not**
claimed. The exact enumeration that E1/E3 must perform, and what each proves:

| query | where | proves | failure handling |
|---|---|---|---|
| `MTLCreateSystemDefaultDevice` / `MTLCopyAllDevices` | `backend_metal.mm:1069-1078` | a device exists and is not low-power-only | record `device_unavailable`, disable arm |
| `supportsFamily:` / `hasUnifiedMemory` | device | family features, UMA assumption | capability flag |
| `[device counterSets]` names | device | which counter sets exist (`timestamp`, `statistic`) | `unavailable`, never 0 |
| `[device sampleTimestamps:gpuTimestamp:]` | device | paired host/GPU clock and its overhead | no cross-domain claim if absent |
| `newCounterSampleBufferWithDescriptor:` | device | sample-buffer creation and storage | fall back to `GPUStart/EndTime` only |
| `supportsCounterSampling:` at stage boundary | device | whether the encoder sampling point is legal | drop the counter, mark invalid |
| `[cb GPUStartTime]/[cb GPUEndTime]` after `Completed` | command buffer | per-command GPU interval | `gpu_time_valid=false` if not finite/ordered |
| `threadExecutionWidth` | pipeline | the 32-lane IQ2 assumption | pipeline disabled (already checked) |

Each result is written to the run manifest with an explicit `supported` /
`unavailable` value. A missing counter is recorded as unavailable and the
trace is marked `descriptive`; it is never imputed or zero-filled. **[V]** for
the API names; **[U]** for every value.

---

## 2. Build and runtime gate chain

```
METAL=1 (Makefile:692-702)                         [build; compile-time]
  └─ -DCOLI_METAL  ──────────────────────────────── [qwen36.c:142-160]
       └─ COLI_METAL_IQ2_XXS nonempty/non-"0"      [qwen36.c:146-157]
            └─ pthread_once → coli_metal_init()    [qwen36.c:144-156]
                 ├─ MTLDevice (system default, else non-low-power)
                 ├─ newLibraryWithSource(shader)
                 ├─ g_iq2_xxs = "mm_iq2_xxs_gemv"
                 ├─ threadExecutionWidth == 32
                 ├─ grid + sign table buffers
                 └─ otherwise pipeline=nil, ready=0, loud stderr
```

Then, per call, an **eligibility** filter and a **backend** filter:

```
eligibility (qwen36.c): type==IQ2_XXS && S==1 && gq_int_ok(I) && registered?
backend (backend_metal.mm:2071-2076): device && pipeline && width &&
                                      y/xq/dx/weights && I>0 && O>0 && I%256==0
storage (backend_metal.mm:2080-2101): resolve(weights) inside a registered slab
                                      OR tensor!=NULL (copy once, then cache)
```

`gq_int_ok` requires `I % 32 == 0` (`ggml_quants.h:3202-3206`), but the
backend further requires `I % 256 == 0` because the native block is 256
elements / 66 bytes (`backend_metal.mm:2074`). Gate/up (`I=2048`) satisfy it;
down (`I=512`) would too, but is not an IQ2 type (§1.4). **[V]**

### 2.1 Environment variables that can affect this surface

| variable | read at | effect |
|---|---|---|
| `Q36_MTP` | service env | enables/disables speculative verify; `0` in C30d runs |
| `Q36_GQ_ZC` | `qwen36.c:4334-4338` | **default 1**: zero-copy expert mmap; `0` copies into slot buffers |
| `COLI_METAL_IQ2_XXS` | `qwen36.c:147,153` | the only IQ2 switch; requires `METAL=1` |
| `Q36_PERF_STATS` | `qwen36.c:72-77` | enables IQ2 Metal/fallback phase counters |
| `Q36_EXEC_PROFILE` | `qwen36.c:1639-1646` | C30d 19-region ledger |
| `COLI_TIMERS` | `qwen36.c:1593` | legacy phase timers |
| `Q36_ATTN_SGEMM`, `Q36_ATTN_ROWBLOCK` | `qwen36.c:5707-5719` | attention path choice (CPU) |
| `GQ_NODECODE` | `qwen36.c:6644` | disables `moe_gq_decode` fast path |
| `Q36_EXP_I8` | `qwen36.c:2074-2078` | **confound**: `1` runs all routed experts through the int8 `matmul_q_idot` path, bypassing the file's IQ2 blocks entirely. Default off; absent from C30d env. Outputs are re-baselined, not bit-identical to the gq path. **[V]** |
| `COLI_METAL_SPIN`, `COLI_METAL_GEMM_MIN`, `COLI_METAL_MOE_EXACT`, `COLI_METAL_UNTRACKED`, `COLI_METAL_RESSET`, `COLI_RTOP8` | `backend_metal.mm:1064-1159,2180` | adjacent Metal experiments, not IQ2 |

The C30d service environment contained none of the Metal variables and no
`Q36_GQ_ZC` (`c30d-baseline-20261201T065800Z/runtime-env.txt`). **[V]**

---

## 3. Capability matrix

Status vocabulary:

- **reachable** — code exists, guards can pass for this checkpoint, storage
  can resolve.
- **guarded-unreachable** — code exists but a verified condition prevents it
  (name the condition).
- **absent** — no implementation.
- **unverified-runtime** — SDK/API exists but the device was not queried.

### 3.1 Routed experts (the only IQ2 weights in this checkpoint)

Shapes: gate `[I=2048, O=512]`, up `[I=2048, O=512]`, down `[I=512, O=2048]`.
Formats differ by projection (§1.4): gate+up are `IQ2_XXS` on layers 0-38
only; down is never IQ2. On a typical IQ2 layer that is 528 KiB of IQ2
gate/up plus 392 KiB of IQ3_XXS down per expert (≈920 KiB), ≈230 MiB per
layer. **[V]**

| operation | phase | rows seen by the op | native Metal | guard / reason | evidence |
|---|---|---|---|---|---|
| expert gate+up | decode (`S==1`), layers 0-38 | 1 per expert | **guarded-unreachable** | layer gate passes only on 0-38; `try2_act` needs `a->S==1` ✓; backend `tensor=NULL` + zero-copy unregistered → `if(!tp) return 0` | `qwen36.c:6539-6549`, `backend_metal.mm:2080-2088` |
| expert gate+up | decode, layer 39 | 1 | **type-ineligible** | `gx->hg/hu == GQ_IQ2_S`, not `GQ_IQ2_XXS` | `qwen36.c:6540`, §1.4 |
| expert gate+up | decode/verify/prefill, MTP block 40 | 1 / n | **type-ineligible** | `Q2_K`, not `GQ_IQ2_XXS` | §1.4 |
| expert down | decode/verify/prefill | 1 / n | **type-ineligible** | `gx->hd` is `IQ3_XXS`/`IQ4_XS`/`Q3_K` on every block; the `hd==GQ_IQ2_XXS` decode branch is dead, and `moe_gq_run` has no down Metal call site at all | `qwen36.c:6589-6602,6720`, §1.4 |
| expert gate+up | verify (`S=2..6`) | `n` pairs/expert | **partial, then storage-blocked** | `a->S==n`; only `n==1` passes, then storage refuses | `qwen36.c:6697-6701` |
| expert gate+up | prefill (`S>6`) | `n` (large) | **partial, then storage-blocked** | same as verify; `n==1` is rare | `qwen36.c:6697-6701` |
| expert gate+up | Vulkan-tier miss (if `VK=1`) | 1 | **guarded-unreachable** | `moe_vk_gq_cpu` passes `tensor=NULL` too; only reached with the VK tier | `qwen36.c:6360-6390` |

**Why storage refuses (decisive):** with `Q36_GQ_ZC` unset, the default is on
(`qwen36.c:4334-4338`). `slot_ensure_allocated` then returns early without
allocating `gqe` (`qwen36.c:4832-4840`), and `load_expert` publishes `zcg/zcu/zcd`
mmap views (`qwen36.c:4947-4988`). `gq_slot_W` returns those views
(`qwen36.c:4361-4363`). No code registers the expert mmap with Metal:
`coli_metal_register` has one call site inside `q36_iq2_gq_alloc`
(`qwen36.c:198-216`), which is skipped for zero-copy slots. `resolve()` scans
only `g_slabs` (`backend_metal.mm:1208-1232`). Therefore
`coli_metal_iq2_xxs_gemv(NULL,…)` returns 0, and every attempted MoE gate/up
call for layers 0-38 falls back to the CPU. **[V]** for the mechanics; the
runtime fallback *rate* is **[I]** until E1/E3 measures it.

### 3.2 Dense trunk, attention, DeltaNet, head

| operation | weight format | dims (decode) | native Metal IQ2 | reason |
|---|---|---|---|---|
| attention q/k/v/o projections | Q5_K/Q6_K | S=1..N | **absent** | type ≠ IQ2; `matmul_d` IQ2 try rejected |
| attention traversal (score/softmax/context) | — | S rows | **absent** | pure CPU OMP / Accelerate SGEMM |
| attention output gate + sigmoid | — | S rows | **absent** | CPU |
| DeltaNet qkv/z/b/a/out projections | Q5_K/Q6_K + f32 | chunk rows | **absent** | `matmul_d`/`matmul`, type ≠ IQ2 |
| DeltaNet conv + gated delta recurrence | f32 state | per row | **absent** | CPU OMP |
| router `ffn_gate_inp` | F32 `[256,2048]` | S rows | **absent** | type ≠ IQ2 |
| shared expert gate/up/down | Q6_K/Q5_K | S rows | **absent** | type ≠ IQ2 |
| lm_head | Q4_K → int8 | 1 or S rows | **absent** | type ≠ IQ2 |
| embedding | Q4_K | rows | **absent** | CPU |
| IQ2 dense tensors (hypothetical) | IQ2_XXS | S=1 | **guarded** | `matmul_d` try, `tensor=&w->iq2_metal`; works if present and `S==1`; **none in this checkpoint** |
| MLX-affine qpack experts | Q4/Q8 affine | 1 | **implemented, not configured** | needs `QWEN36_QPACK=<dir>`; different representation |
| batched MoE block (`fmt` 1/2/4/5/6) | int8/int4/fp8 | R rows | **implemented, not IQ2** | `qwen36.c` never calls it |

**Net:** with the current checkpoint and default storage, **no IQ2 Metal
dispatch occurs in any phase**, even if a `METAL=1` binary is built and
`COLI_METAL_IQ2_XXS=1` is set. **[V]**

### 3.3 Fallback-reason catalogue (ordered by where it fires)

| # | reason | location | observable today? |
|---|---|---|---|
| R1 | build has no `COLI_METAL` (`METAL=0`) | `qwen36.c:158-159` | no: silent CPU |
| R2 | `COLI_METAL_IQ2_XXS` unset/`0` | `qwen36.c:153-154` | no |
| R3 | `coli_metal_init` failed (device/pipeline/table/SIMD width) | `qwen36.c:148-150`, `backend_metal.mm:1133-1143` | stderr once |
| R4 | weight type ≠ `GQ_IQ2_XXS` | `qwen36.c:2523,2533,2542` | no |
| R5 | activation rows ≠ 1 | same | no |
| R6 | `!gq_int_ok(t,I)` (`I%32`, exact mode) | `qwen36.c:2523`, `ggml_quants.h:3202-3206` | no |
| R7 | backend `I%256 != 0` | `backend_metal.mm:2072` | no |
| R8 | backend device/pipeline/SIMD null | `backend_metal.mm:2071` | no |
| R9 | weight range not in a registered slab and `tensor==NULL` | `backend_metal.mm:2080-2088` | **no — the current default for experts** |
| R10 | scratch allocation failed | `backend_metal.mm:2105-2109` | no |
| R11 | command buffer / encoder creation failed | `backend_metal.mm:2115-2118` | no |
| R12 | GPU status ≠ Completed (fault) | `backend_metal.mm:2134-2138` | stderr |
| R13 | `gq_act_set` OOM (dense `try`) | `qwen36.c:2525` | no |
| R14 | decode preconditions (slot/cap/width) decline | `qwen36.c:6491-6495` | ledger `dec_moe_matmul` |
| R15 | layer-level format gate: `hg`/`hu`/`hd` all IQ2 required | `qwen36.c:6540,6590` | no — **always trips on `hd`** |
| R16 | down projection format is never IQ2 (IQ3_XXS/IQ4_XS/Q3_K) | §1.4; `qwen36.c:6720` | no — structural |
| R17 | layer 39 gate/up is `IQ2_S`; MTP block is `Q2_K` | §1.4 | no — structural |

Only R3 and R12 print; R9 and R15/R16 — the ones that actually dominate —
are entirely silent. The C30d ledger books the CPU work, so an "all CPU" trace
is internally consistent and would not reveal that Metal was requested. **This
is the exact failure mode the specification forbids accepting as a GPU
result.** **[V]**

---

## 4. Existing telemetry surface (what can be reused, what must be added)

| surface | granularity | fields | gap for C30e |
|---|---|---|---|
| C30d 19-region ledger (`qwen36.c:1605-1698`) | per-region aggregate per request | `calls, wall_s, capacity_s, body_s, worker_min/max, workers, team_min/max` | no spans, no IDs, no timestamps, no GPU |
| legacy timers (`qwen36.c:1590-1738`) | phase seconds | deltanet/attention/moe/shared/router/lm_head | aggregates only |
| `ColiMetalIq2Timing` (`backend_metal.h:83-98`) | per synchronous call | resolve, copy, alloc, activation, encode+submit+wait, GPU exec, output copy | no dispatch ID, queue ID, per-event record |
| `Q36_PERF_STATS` IQ2 counters (`qwen36.c:70-86,9496-9506`) | per phase | metal/fallback counts | **MoE decode/run do not increment fallback** |
| `coli_metal_moe_counts/times` (`backend_metal.mm:894-900`) | per process | ok/fallback/expert counts, setup/gpu/scatter | not used by qwen36's IQ2 path |
| `coli_metal_attn_counts/lat` | per process | attention wall/kernel/sched | not IQ2 |
| passive observer (`c/tools/serve_observer.py`) | 1 Hz host + request JSONL | RSS, CPU%, load, whitelisted timings | external only; no worker/GPU causality |
| C30d runtime gate (`c30d_preflight.py`) | request rows | 57 checks | aggregate relations, no spans |

No Perfetto/Chrome-trace converter and no span schema exist anywhere in the
tree (repo-wide search). **[V]**

---

## 5. Implementation map — where the observer attaches

The rule is: **co-locate new spans next to existing ledger calls, never
replace them.** The C30d `exec_*` aggregates and the 19 region identities
remain byte-for-byte the compatibility baseline.

### 5.1 Structural anchors

| anchor | file:line | symbol | trace event(s) |
|---|---|---|---|
| request begin/end | `qwen36.c:10103-10138` | prompt/prefill timing scope | `observer` region open/close, `request_id` mint/destroy |
| forward begin/end | `qwen36.c:7630-7680` | `layers_forward_control()` | `task` forward envelope |
| layer begin/end | `qwen36.c:7634-7678` | per-layer loop | `task` layer envelope |
| phase signal | `qwen36.c:59-65,9445-9457` | `q36_perf_phase`, `q36_prefill_active` | `phase` attribute on every event |
| C30d ledger get/set | `qwen36.c:1647-1698` | `g_exec`, `q36_exec_*` | reconciliation source |

### 5.2 CPU task and region insertion points (19-region preserving)

| C30d region | file:line | symbol | proposed trace task family |
|---|---|---|---|
| `pre_attn` | `qwen36.c:5737-5789` | attention row-block prefill | `attn/traverse`, rows, team |
| `pre_attn_sgemm` | `qwen36.c:5716-5718` | Accelerate SGEMM prefill | `attn/sgemm` serial envelope, `external_pool=accelerate` |
| `verify_attn` | `qwen36.c:5832-5888` | attention verify rows | `attn/traverse` |
| `dec_attn` | `qwen36.c:5832-5888` | attention decode | `attn/traverse` |
| `pre_dn_conv` | enum only (`qwen36.c:1626`) | no emitter | emit `unavailable` region note, do not invent |
| `pre_dn_rec` | `qwen36.c:7355` (per-row only) | DeltaNet recurrence | `dn/rec` when reached |
| `dec_dn_rec` | `qwen36.c:7355-7400` | DeltaNet recurrence | `dn/rec` |
| `verify_dn_rec` | `qwen36.c:7355-7400` | DeltaNet recurrence | `dn/rec` |
| `pre_moe_whole` / `verify_moe_whole` / `dec_moe_whole` | `qwen36.c:6646-6658,6731-6732` | `moe_gq_run` envelope | `moe` envelope (parent) |
| `pre_moe` / `verify_moe` / `dec_moe_gu` / `dec_moe_down` | `qwen36.c:6551-6567,6605-6621`, `ggml_quants.h:3318-3332,3346-3363` | row loops | `moe.gu`, `moe.down` child tasks |
| `pre_moe_hold` / `verify_moe_hold` / `dec_moe_hold` | `qwen36.c:6498-6500,6676-6678` | `expert_hold` | `moe.hold` subset |
| `dec_moe_matmul` | `qwen36.c:6655-6656` | S==1 generic fallback | `moe.fallback` child |

Additional task boundaries that C30d aggregates but does not isolate:

| boundary | file:line | task |
|---|---|---|
| attention q/k/v projections | `qwen36.c:5638-5640` | `attn/qkv` (one per matrix) |
| attention o_proj | `qwen36.c:5926` | `attn/o` |
| DeltaNet projections | `qwen36.c:7224-7225,7435` | `dn/proj` |
| MoE router | `qwen36.c:6758,7044` | `moe/route` |
| shared expert | `qwen36.c:5960-5977,6986-6989` | `moe/shared` |
| expert accumulate | `qwen36.c:6624-6632,6724-6727` | `moe/accum` |
| lm_head | `qwen36.c:7748,7997-8015` | `head/logits` |

### 5.3 Metal lifecycle insertion points

| point | file:line | record |
|---|---|---|
| Metal init / failure | `qwen36.c:146-156`; `backend_metal.mm:1062-1143` | `observer` capabilities + reason (R3) |
| eligibility decision | `qwen36.c:2521-2550`, `6539-6549`, `6589-6602`, `6697-6701` | `edge`/`gpu` attempt: eligible? reason? storage resolved? |
| weight resolve | `backend_metal.mm:2079-2101` | `gpu.weight` {registered, copied, bytes, ns} |
| scratch + activation copy | `backend_metal.mm:2102-2113` | `gpu.stage` |
| command buffer create/encode | `backend_metal.mm:2115-2127` | `gpu.command` encode; `gpu.dispatch` grid/threadgroup/pipeline |
| commit / wait | `backend_metal.mm:2128` | `gpu.command` committed / completed |
| GPU timestamps | `backend_metal.mm:2129-2133` | `gpu.command` `gpu_start_ns/gpu_end_ns/gpu_time_valid` |
| status / fault | `backend_metal.mm:2134-2138` | `gpu.error` |
| output copy | `backend_metal.mm:2139-2143` | `gpu.consume` |
| batched MoE (not IQ2) | `backend_metal.mm:2157-2364` | same shape, reserved for completeness |

### 5.4 Hierarchy and no-double-count rules

```
forward (task)
└─ layer (task)
   ├─ attention (child of layer)
   │  ├─ qkv / o projections (children)
   │  └─ traversal (child)            ← pre_attn / verify_attn / dec_attn
   ├─ deltanet (child of layer)
   │  ├─ projections (child)
   │  └─ rec / conv (child)           ← *_dn_rec
   └─ moe (child of layer)
      ├─ route (child)
      ├─ hold (child, subset of moe)  ← *_moe_hold
      ├─ gu (child, subset of moe)    ← dec_moe_gu / *_moe
      ├─ down (child, subset of moe)  ← dec_moe_down / *_moe
      ├─ accumulate (child)
      └─ gpu command (grandchild of gu only; down is CPU)
```

Rules: a parent's `elapsed_ns` may overlap children; only `exclusive_ns`
(field present only on envelopes) may be summed. GPU command time is a
**property of the producing task**, not an additional CPU child — never add
GPU `gpu_end-gpu_start` to CPU elapsed. The C30d top-level phase sum continues
to use envelopes only. **[V]** from `qwen36.c:1607-1624`.

### 5.5 Hazards the implementation must explicitly handle

1. `moe_gq_decode` calls `try2_act` per expert; a first-GEMV success followed
   by a second-GEMV failure causes the CPU to recompute **both** gate and up
   (`qwen36.c:2545-2549,6545-6546`). The trace must record the wasted GPU
   dispatch and the CPU redo, not hide it.
2. `moe_gq_run` may run a **mixed** dispatch in verify: experts with `n==1`
   attempt Metal, `n>1` go CPU. Span tags must carry `rows` and `dispatch`
   per expert, or the phase aggregate becomes uninterpretable.
3. `moe_gq_decode`/`moe_gq_run` do **not** increment the IQ2 fallback counter
   (R9/R15/R16 silent). The observer must emit an explicit `fallback` event with
   reason; do not infer from the absence of a GPU event.
4. `pre_dn_conv` and (in prompt blocks) `pre_dn_rec` have no emitter. Emit a
   declared-but-unavailable region marker; do not synthesize time.
5. `matmul_d` is called *inside* attention/DeltaNet; a naive task per call
   would double-count with `attn/qkv`. Link it as a child or project it.
6. `g_iq2_mtx` serializes all IQ2 calls; a completion queue must preserve
   per-call ordering even if events are drained asynchronously.

---

## 6. Trace contract (design; implementation in E2)

### 6.1 Identity and privacy

- `schema_version`: literal `"c30e-1"`.
- `run_id`: UUIDv4 generated at engine start; never derived from a request.
- `request_id`: random 64-bit hex per run, mapped in memory to the session.
  The map is destroyed (`explicit_bzero`) at finalization unless a separate
  retention rule is authorized.
- `forward_id`: monotonic per request.
- `token_or_row`: decode token index, or row index within a prefill/verify
  chunk.
- `layer`: 0..39.
- `phase`: `prefill|decode|verify|maintenance`.
- `task_id`: deterministic within a run, grammar
  `r:<hex>/f:<n>/l:<n>/t:<op>[:expert:<id>][:row:<n>]`, length ≤ 160.
- `parent_task_id`, `dependency_ids`: same grammar.
- `source_symbol`, `clock_domain`, `t_ns`, `validity_flags`, `drop_epoch`.

**Never emitted:** prompt/completion/tool text, token ids or decoded text,
request bodies, credentials/keys, absolute model paths, environment dumps.
`model_id` is `sha256(basename)[:12]`. External export hashes any tag that
could identify a user or session. A validator enforces a **key allowlist**
and rejects any string field not in it.

### 6.2 Clocks and correlation

**Post-E0 architectural correction (proposal, not an E0 runtime result):**
The [consolidated clock contract](C30E_PREINSTALLATION_OBSERVER_CONTRACT.md#3-clock-domain-correction-and-numerical-validity)
distinguishes command-buffer `GPUStartTime`/`GPUEndTime` (host-time seconds
relative to system Mach time, valid after completion) from raw device-clock
counter samples (paired CPU/GPU calibration required). The E0 bullets below
and validator V6–V7 describe the historical design and are **not** an
instruction to require raw device-clock calibration for command-buffer host
timestamps. Before aligning command timestamps with application
`CLOCK_MONOTONIC` events, validate the host origins, conversion and uncertainty;
if invalid, retain distinct lanes and prohibit cross-domain comparison.

```
host monotonic (CLOCK_MONOTONIC, ns)  ─── application, CPU, OMP
GPU host clock (CFTimeInterval → ns)  ─── GPUStartTime/GPUEndTime after completion
GPU device clock (MTLTimestamp)       ─── sampleTimestamps, calibration only
```

- All application events use one host clock. `tm_now()` currently returns
  milliseconds (`qwen36.c:1592`); the trace uses a nanosecond variant of the
  same clock so it composes with existing timers.
- GPU ranges are placed on the host line **only** when a calibration record
  exists. Required fields: samples `(host_ns, gpu_ns)`, affine coefficients,
  max residual, and `clock_error_ns`.
- On macOS `GPUStartTime/GPUEndTime` are documented as *host* times, but E0
  does not assume validity: `gpu_time_valid` is set only if both are finite,
  non-zero, after `Completed`, and `end ≥ start`.
- Without calibration, GPU events carry `clock_domain="gpu_device"` and are
  plotted on a separate lane; no overlap claim is made.
- Calibration sampling is rate-limited (≤ 1 Hz) and never inserted in an
  inner loop.

### 6.3 Event families (minimum fields)

| family | fields |
|---|---|
| `task` | `task_id, parent_task_id, state, phase, layer, rows, work{I,O,S,expert}, logical_worker, os_tid, t_begin_ns, t_end_ns, elapsed_ns, scheduled_cpu_ns, exclusive_ns?` |
| `edge` | `from, to, kind (dependency/barrier/buffer/state/resource/policy), observed (bool)` |
| `cpu` | `team, logical_worker, os_tid, scheduled_in_ns, scheduled_out_ns, block_reason` |
| `sync` | `resource, blocked_ns, unblocked_ns, owner, reason (barrier/scheduler/dependency/resource/unknown)` |
| `gpu` | `device_id, queue_id, command_id, encoder_id, dispatch_id, pipeline, grid, threadgroup, host_encode_ns, host_commit_ns, scheduled_ns, gpu_start_ns, gpu_end_ns, completed_ns, host_consume_ns, gpu_time_valid` |
| `resource` | `name, value, unit, source, validity` (no synthetic bandwidth/occupancy) |
| `observer` | `tier, capabilities[], sampling_rate, buffer_capacity, events_written, drops, bytes, clock_error_ns, overhead_ns` |

Every task records `elapsed_ns` and, when obtainable, `scheduled_cpu_ns`.
Residual interval is classified as `running`, `runnable_not_scheduled`,
`dependency_wait`, `barrier_wait`, `resource_wait`, `external_pool`, `unknown`.

### 6.4 Buffering, overflow and drop accounting

- One fixed-size ring per CPU producer (thread-local), default 4096 records.
  A record is a fixed 64-byte struct; variable strings go to a per-producer
  side arena with bounded length.
- One bounded GPU-completion queue drained by the same collector.
- Writes are thread-local and lock-free; a single collector serializes.
- `seq` is per-producer, strictly increasing. Gaps are legal only when a
  `drop` record names `first_missing_seq` and `count`.
- `drop_epoch` increments on each producer overflow; readers never compare
  timestamps across epochs without the marker.
- Per-run budgets: events, bytes and duration. On exceed: stop, emit a
  `truncated` observer record, set `complete_for_critical_path=false`.
- No atomic, allocation, lock, `sysctl`, counter read or file write in an
  inner row/kernel loop. Sampling points are phase/task boundaries.

### 6.5 C30d compatibility

- The 19 `exec_*` aggregates continue to be emitted unchanged.
- The trace validator recomputes each region's `calls` and envelope
  `wall/capacity/body` from task events and compares to the legacy ledger
  (exact call count; time within a documented tolerance).
- Any mismatch fails the trace; it is never "adjusted" to agree.
- `pre_dn_conv` / prompt `pre_dn_rec` are declared `unavailable`, not zero.

---

## 7. E1 development proposal (for review and authorization)

### 7.1 Why development is required before surveillance

C30e cannot produce GPU evidence while (a) the binary has no Metal, (b)
expert weights are not registered, and (c) no multi-row IQ2 kernel exists.
E1 must create the minimum reachable surface, then qualify it. This is
capability development, not a scheduler change.

### 7.2 Proposed changes (all opt-in, default off)

**D1 — Register zero-copy expert slabs (capability, no math change).**
After `gguf_zc_init()` maps a shard, register a 16 KiB-aligned prefix of the
mapping with `coli_metal_register`. Experts are read-only, so the existing
`resolve()` path then answers `tensor=NULL` calls without copying. Guard:
new env `COLI_METAL_IQ2_ZC_REG=1` (default off).

Alignment constraint **[V]**: expert tensor offsets are 32-byte aligned but
not 16 KiB aligned (observed `off % 16384 = 8192, 0, 8960, 768, …`), and
`coli_metal_register` rejects a non-16 KiB base or length
(`backend_metal.mm:1172-1177`). D1 must therefore register the whole shard
mapping rounded down to 16 KiB, not each tensor; correctness then depends only
on the registered range covering the expert bytes (it does, since the shard
mapping contains the file).

Risk: an ~11.8 GB `MTLBuffer` view over a read-only mmap on a 16 GB machine.
Two unverified points must be handled explicitly **[U]**: (a) whether Metal
accepts a file-backed mapping as a no-copy shared buffer without wiring or
copying it (if `newBufferWithBytesNoCopy` returns nil, D1 must fail closed and
log, not proceed); (b) `coli_metal_register` currently returns `void` and
silently ignores rejects (`backend_metal.mm:1172-1177`), so E1 needs a
status-returning variant or a post-registration `resolve()` probe to know
whether the slab is usable. E1 must measure resident/page behavior and abort
if pressure/compression appears. If a whole-shard registration is
unacceptable, the fallback is `Q36_GQ_ZC=0`, which copies experts into
registered `gqe` slabs but changes the baseline memory/warm-up profile — a
reviewer decision (§9.2.3).

**D2 — Batched IQ2 GEMV (multi-row), gate/up only.**
Add `mm_iq2_xxs_gemm` with `batch` and a `uint3 threadgroup_position`; grid
`(ceil(O/4), batch, 1)`, same 128-thread group, same block decode and
`simd_sum`. Keep the existing `mm_iq2_xxs_gemv` for `S==1` untouched so the
decode baseline is **bit-identical**. Host entry
`coli_metal_iq2_xxs_gemm(..., batch, I, O)` with scratch
`batch*(I + 4*I/32 + 4*O)` bytes. Guard: `COLI_METAL_IQ2_XXS_BATCH=1`
(default off), `batch ≤ 64` per call, chunk otherwise. **D2 is scoped to the
gate/up matrices**, which are the only IQ2 case in this checkpoint; the test
shape `(512,2048,…)` for a hypothetical IQ2 down is retained only as API
coverage, not as a checkpoint path.

**D3 — Fuse gate+up into one command buffer.**
Encode two dispatches (or one double-output kernel) and wait once, halving
the synchronous command-buffer count for the dominant decode pair. Guard:
`COLI_METAL_IQ2_FUSE_GU=1` (default off). With gate/up only, decode would
issue up to 2 synchronous command buffers per expert × 8 experts × 39
IQ2-bearing layers = **624 per token** if every call were eligible (down is
type-ineligible, §1.4; the earlier 960 figure assumed an IQ2 down that does
not exist). **[V]** structural count; latency significance is **[I]** until
measured.

**D4 — Route the new paths through per-matrix, not per-layer, type checks.**
`moe_gq_decode`'s decode gate must not be used as a layer-level GPU decision:
`metal_down` tests `gx->hd==GQ_IQ2_XXS` (`qwen36.c:6590`), which is dead
because `hd` is never IQ2, and `metal_gu` tests only `hg`/`hu`
(`qwen36.c:6540`). Replace the pair with a per-matrix gate/up test, keeping
down on the CPU. `moe_gq_run` uses D2 for `n>1` gate/up. **No down Metal call
site is added** — it would still be type-ineligible. Fallback remains
`gq_matmul*`. Each attempt emits an explicit eligibility/fallback record
(R9/R15/R16 made observable).

**D5 (out of scope unless separately authorized) — IQ3_XXS down kernel.**
The down projection is 3.5 GiB `IQ3_XXS` plus 0.5 GiB `IQ4_XS`/`Q3_K`. A GPU
MoE story that claims "routed experts on Metal" would need a new IQ3 kernel
and is **not** part of C30e's IQ2 scope. E0 records this as a known coverage
limit (≈53% of expert bytes), not as a defect.

### 7.3 Numerical and state correctness contract (unchanged tolerances)

- `batch == 1` via the new host entry must produce **byte-identical** output
  to the legacy `coli_metal_iq2_xxs_gemv`.
- For `batch > 1`, each row must match the CPU integer reference
  (`gq_matmul`) at the existing `max_norm ≤ 1e-5` and the dequantized f32
  reference at `max_norm ≤ 1e-2`, exactly as
  `c/tests/test_iq2_xxs_metal.c:86-93`.
- For each phase separately (decode, verify, prefill): positive GPU
  dispatch/completion, numerical match, and full-forward token/logit
  equivalence against the CPU arm over a fixed prompt.
- Speculative verify additionally requires state equality after
  reject/rollback (`m->snap_rec`/`snap_conv` bytes).
- No tolerance-contract change is proposed; any change needs explicit user
  approval (spec §7/E3).

### 7.4 Qualification tests to add (E1, under build authorization)

1. Extend `c/tests/test_iq2_xxs_metal.c` with batch shapes
   `(I,O,batch)` = `(2048,512,1..8)` (the checkpoint's gate/up pair), plus
   `(512,2048,1..8)` as API coverage for a hypothetical IQ2 down,
   `I=1024,O=13,batch=5` and an `I%256!=0` negative.
2. Negative cases: unregistered weight + `tensor=NULL` → 0; batch 0 → 0;
   init failure → 0; CPU fallback exactly reproduces the reference.
3. Mixed verify fixture: one expert `n==1`, one `n>1`; assert both spans and
   identical results.
4. Per-layer format fixture: layer 39 (`IQ2_S` gate/up) and the MTP block
   (`Q2_K`) must never attempt IQ2 Metal, and must produce identical logits.
5. Memory: peak RSS, Metal allocation stats, scratch growth; abort on
   pressure/compression.
6. Stability: repeated dispatch loop with error-status checks; no leak on
   `coli_metal_shutdown`.
7. `c/qwen36` and `c/qwen36.c30d` remain untouched; E1 uses a new side
   binary (`c/qwen36.c30e`) with hashes archived.

### 7.5 Cost, risk and stop rule

- Estimated effort: D1 0.5-1 day; D2 0.5-1 day; D3 0.5 day; tests 1 day.
- Principal risks: launch/sync overhead dominates (negative), unified-memory
  contention with six CPU workers, 11.8 GB buffer residency, mixed-dispatch
  correctness, and the silent-fallback trap.
- **Stop rule:** if measured GPU end-to-end per expert row is not better than
  the CPU kernel, or if memory pressure/thermal comparability fails, E1
  reports a negative capability finding and C30e does **not** proceed to
  intensive GPU surveillance. It then recommends either a narrow C31
  experiment or no placement change.

---

## 8. Offline validator design (implemented in E2, specified here)

`c/tools/c30e_trace_validate.py` (new in E2) consumes trace JSONL + the C30d
timings JSONL and exits 0 only on PASS.

| id | check |
|---|---|
| V1 | `schema_version == "c30e-1"`; all required identity fields typed |
| V2 | `task_id` grammar/length; `parent`/`deps` resolve within the run or are `external` |
| V3 | per-producer `seq` strictly increasing; gaps accounted by a `drop` record |
| V4 | `drop_epoch` monotonic; drop totals equal declared observer drops |
| V5 | begin precedes end; no end without begin; `elapsed == end-begin` |
| V6 | `gpu_time_valid` only with a calibration record; `end ≥ start ≥ 0` |
| V7 | GPU lifecycle order: encode ≤ commit ≤ scheduled ≤ completed ≤ consume |
| V8 | GPU command/dispatch IDs nest under exactly one command/encoder |
| V9 | phase legality (e.g. `down` not booked as prefill-only; verify rows) |
| V10 | work units sane (`rows>0`, `I>0`, `O>0`, `I%32==0` where int path) |
| V11 | 19-region reconciliation against `exec_*` (calls exact, time tolerance) |
| V12 | no parent+child double count in phase sums; envelopes only |
| V13 | privacy: key allowlist; no forbidden substrings/values; `model_id` hashed |
| V14 | `complete_for_critical_path` consistent with mandatory families/drops |
| V15 | observer-off fixture: zero events, zero state mutation |
| V16 | deterministic fixtures reproduce golden traces (IDs normalized) |

Fixtures required by the spec (E2): CPU-only, one OMP barrier, known
dependency chain, independent ready pair, `S==1` eligible Metal, supported and
unsupported `S>1`, backend init failure, explicit CPU fallback, ring
overflow, missing clock pair, invalid counter, parent/child no-double-count.
A trace that cannot make a critical-path claim must still validate as
*descriptive*, with `complete_for_critical_path=false`.
**V6/V7 correction:** split host-time command-buffer timestamp validity
(completed, finite, ordered) from origin-conversion validity for comparison
with application timestamps; require paired calibration only for raw
GPU-device counters. Enforce optional lifecycle ordering with stated clock
uncertainty, never by comparing unconverted domains.

---

## 9. E0 gate: findings and decisions requested

### 9.1 Findings (all [V] unless marked)

- **F1.** Production and C30d binaries contain no Metal code; the Metal arm
  cannot be produced from them.
- **F2.** With default zero-copy experts, the IQ2 MoE path cannot resolve
  weights and silently falls back; this is the current default.
- **F3.** The only native IQ2 kernel is `S==1`; verify/prefill are CPU, and
  verify may be mixed per expert.
- **F4.** Down is **type-ineligible**, not merely missing a call site: every
  `ffn_down_exps` tensor is `IQ3_XXS`, `IQ4_XS` or `Q3_K`. The
  `hd==GQ_IQ2_XXS` branches are dead for this checkpoint, and no IQ2 down
  kernel can change that.
- **F5.** The batched async MoE path exists but excludes IQ2 and is unused by
  `qwen36.c`.
- **F6.** Fallback reasons R9/R15/R16 are not counted today; an "all CPU"
  trace is internally consistent and would not disclose a failed Metal
  request.
- **F7.** Existing telemetry is aggregate-only; no spans, Perfetto export,
  dispatch IDs, or counter samples exist.
- **F8.** SDK declares lifecycle/counters/timestamps; device support is
  unverified ([U]) and must be enumerated in E3.
- **F9.** On arm64 the Metal switch does not change IQ2 weight layout
  (`GQ_R16_ON` is x86-only), so a future A/B is not confounded by layout.
- **F10.** Decode would issue up to 624 synchronous command buffers/token in
  the fully-eligible gate/up-only case; the cost is structural and must be
  measured before any throughput claim.
- **F11.** IQ2 coverage is bounded: only gate+up on layers 0-38 are IQ2
  (5.03 GiB, ~53% of expert bytes). Down (~4.0 GiB) and layers 39/MTP are
  non-IQ2. A positive IQ2 result cannot be generalized to "MoE on GPU".
- **F12.** Expert tensor offsets are not 16 KiB aligned, so D1 must register a
  shard-level range; per-tensor registration is not possible without a
  realignment/copy step.

### 9.2 Decisions requested at this gate

1. **Approve E0** as the capability/source matrix and implementation map.
2. **Authorize E1** (D1-D4) as limited capability development on a new side
   binary, with `c/qwen36` and `c/qwen36.c30d` preserved and untouched.
3. **Confirm the storage strategy** for expert registration: prefer D1
   (register the zero-copy mmap) over forcing `Q36_GQ_ZC=0`, unless the
   reviewer prefers the copying-slot arm for memory-safety reasons.
4. **Confirm the scope limit**: C30e qualifies IQ2 gate/up only. Down stays
   CPU, and no IQ3 kernel (D5) is authorized here.
5. **Confirm the numerical contract** stays at the existing tolerances
   (1e-5 int reference, 1e-2 f32 reference; `batch==1` byte-identical).
6. **Confirm the stop rule**: a negative GPU-cost result ends GPU
   surveillance rather than triggering a scheduler change.

### 9.3 What was not done (authorization boundary)

No compile, build, test execution, model load, service start/stop, profiling
capture, configuration change, download, or write outside
`docs/experiments/` was performed. No C30d artifact, binary, log or source
file was modified. C31 design is not started.

Static tooling used: `git`, `shasum`, `nm`, `otool`, `strings`, `grep`/`sed`,
and a small read-only Python decoder that read only the GGUF header/tensor
directory (names, shapes, dtypes, offsets). The decoder opened the file `rb`
and never read tensor payloads; no engine, test binary or service was
executed. **[V]**

---

## Appendix A — 19-region index (unchanged, quoted from source)

`qwen36.c:1625-1629`:

```
XPRE_ATTN, XDEC_ATTN, XVERIFY_ATTN, XPRE_ATTN_SGEMM,
XPRE_DN_CONV, XPRE_DN_REC, XDEC_DN_REC, XVERIFY_DN_REC,
XPRE_MOE, XDEC_MOE_GU, XDEC_MOE_DOWN, XDEC_MOE_MATMUL,
XVERIFY_MOE, XVERIFY_MOE_WHOLE, XVERIFY_MOE_HOLD,
XPRE_MOE_WHOLE, XPRE_MOE_HOLD, XDEC_MOE_WHOLE, XDEC_MOE_HOLD
```

Emit names in the same order at `qwen36.c:1674-1680`. Envelope-only
top-level sums at `qwen36.c:1607-1624`. Dormant regions: `pre_dn_conv`
(no emitter) and `pre_dn_rec` (per-row path only). **[V]**

## Appendix B — sources read

- `C30E_CPU_METAL_EXECUTION_SURVEILLANCE.md`
- `C30D_BASELINE_AND_QUALIFICATION.md`, `C30D_TASK_CATALOGUE_SUMMARY.md`,
  `C30D_INDEPENDENT_TASK_CATALOGUE.md`, `C30C_TASK_DEPENDENCY_MAP.md`
- `QWEN36_EXECUTION_ARCHITECTURE_AUDIT.md:191-255`
- `REAL_AGENT_SERVING_OBSERVER.md`, `c/tools/serve_observer.py`
- `c/qwen36.c`, `c/ggml_quants.h`, `c/backend_metal.h`, `c/backend_metal.mm`,
  `c/tests/test_iq2_xxs_metal.c`
- `researchLogs/logs/c30d-runtime-r2-20261202/`,
  `researchLogs/logs/colibri-c12-workloads/c30d_{preflight,workload,compare}.py`
- Metal SDK headers listed in §1.5
