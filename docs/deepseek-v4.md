# DeepSeek V4 target engine (CPU + optional CUDA tier)

[简体中文](deepseek-v4.zh-CN.md) (older; this English page is the reference)

DeepSeek V4 Flash runs from the official sharded safetensors checkpoint with
no conversion: routed experts stay native fp4, the dense set stays fp8-e4m3
with UE8M0 block scales, MLA + DSA sparse attention, 43 layers, 256 routed
experts + 1 shared, top-6. The engine is CPU-first and CPU-canonical: every
piece of state lives in host memory, and an optional CUDA tier accelerates
prefill and decode stage by stage, falling back to the CPU reference for any
stage it declines. Every GPU stage was accepted only when it reproduced the
engine's CPU reference on greedy text; what "identical" can and cannot mean
across kernels and cache states is spelled out in [Validation](#validation).

## Windows release (recommended)

Windows users do not need to build or copy an engine manually. Download and
unpack the [latest Windows release](https://github.com/JustVugg/colibri/releases/latest),
then start Colibri through the release launcher:

```powershell
coli.cmd web --model F:\path\to\DeepSeek-V4-Flash
```

The launcher reads the checkpoint's `config.json`, selects `deepseek_v4` from
its `model_type`, and starts the matching prebuilt engine. The archive also
contains the CUDA backend; hardware detection and the safe initial CPU/GPU
plan are automatic. Use `coli.cmd doctor --model F:\path\to\DeepSeek-V4-Flash`
to inspect that plan before changing any of the advanced CUDA controls below.

The build instructions in this document are for contributors and custom
builds. Do not mix an engine built from current source into an older release:
the launcher, family registry, engine, and backend libraries are one versioned
unit.

## Scope

- Production code is in `c/deepseek_v4.c` (amalgamated units); the public
  engine/session API is `c/deepseek_v4.h`. The CUDA tier is
  `c/backend_cuda_dsv4.cu` (+ `backend_loader_dsv4.c` on Windows).
- Official sharded safetensors checkpoints load through shared `st.h`;
  standard MXFP4 matmul uses shared `quant.h`.
- Unified `c/coli` routes `run`, `chat`, `serve`, and `web` to V4; `serve` is
  the OpenAI/Anthropic-compatible gateway (`c/openai_server.py`): it renders
  OpenAI and Anthropic tools into V4's native prompt contract and parses DSML
  call blocks back into each protocol (see the
  [per-engine API matrix](api.md#tool-calling-support)); grammar remains
  unsupported.
- Serving is greedy, one KV slot; speculative drafting exists and is off by
  default (`V4_DRAFT`, `V4_MTP`).
- Build targets: x86-64/aarch64 Linux, Windows/MSYS2, arm64 macOS (CPU);
  CUDA tier on Windows (runtime DLL) and Linux (`CUDA=1`, direct link;
  verified under WSL2).

Destroy every session before destroying its engine.

## Memory policy

A checkpoint has 43 transformer layers, hidden size 4096, and 256 routed
experts per sparse layer with top-k 6. Dense weights occupy about 6.27 GiB and
a resident BF16 output head about 1.06 GiB. Routed-expert weights (~137 GiB
on disk, ~12.6 MB each) are streamed and cached according to the RAM budget:
the planner reserves workspace and a minimum expert working set, then enables
dense/head residency and grows the expert cache when memory permits.
`--ram GiB` is a planner budget, not an OS-enforced limit; without it the
budget is derived from available OS memory. `COLI_MODEL_MIRROR=<dir>` (a
second copy of the checkpoint on another SSD) splits expert reads across two
drives — measured 2× read bandwidth; on this workload the two NVMe are the
limit for both prefill refill and decode (see Performance).

## Download

```bash
hf download deepseek-ai/DeepSeek-V4-Flash-0731 \
  --local-dir /path/to/DeepSeek-V4-Flash
```

The REAP-pruned 150B variant loads with the same engine and needs no
conversion either. It keeps the official FP4 expert layout and the official
dense FP8, and drops 124 of the 256 routed experts per layer:

```bash
hf download puwaer/DeepSeek-V4-Flash-0731-reap-150b \
  --local-dir /path/to/DeepSeek-V4-Flash-reap-150b
```

85 GB on disk instead of 167. Its shards pack an expert's three weights and
three scales non-contiguously, sometimes across shards; the engine reads such
experts per matrix and takes the original contiguous fast path everywhere else
(#1310). The banner reports it by its measured geometry, `43L x 132E`, rather
than the 284B of the official checkpoint, because that number is not its.

Its experts take 76 GB, about half the official checkpoint's, so the RAM that suits the official
checkpoint does not carry over, and more is not always faster: on a 128 GB
Threadripper PRO 3975WX (#1906) `--ram 64` decoded 0.768 tok/s, 90 and 100
0.745, 120 0.765. Two or three runs of your own prompt at different `--ram`
values find the best one for a machine.

A download can finish with a truncated shard even when the client reports
success. If `st.h` rejects a shard as out of bounds, compare every local shard
size with the Hugging Face repository before treating it as an engine failure.

## Build

CPU engine (all platforms):

```bash
cd c
make deepseek-v4            # ARCH=native for the local CPU (default x86-64-v3)
```

The build uses link-time optimization by default. A gcc built without it (the
portable w64devkit on Windows says `LTO support has not been enabled in this
configuration`) builds with `make deepseek-v4 LTO=0`.

On Windows, build it with clang (#2286). MSYS2's gcc links MinGW's libgomp,
whose barriers always sleep on a semaphore: the `OMP_WAIT_POLICY=active` and
`GOMP_SPINCOUNT` that `coli` sets for this engine change nothing there, and each
of a token's many small parallel regions pays a thread wake-up. clang links LLVM's
libomp, whose team spins between regions (on Windows `coli` also sets
`KMP_BLOCKTIME=200` with the active policy, so the team sleeps 200 ms after the
last region instead of spinning forever; `OMP_WAIT_POLICY=passive` makes it sleep
at once). The release builds it this way. From source, in the MSYS2 UCRT64 shell:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-clang mingw-w64-ucrt-x86_64-llvm-openmp
make deepseek-v4 CC=clang   # libomp.a is linked in: no extra DLL beside the .exe
```

(An MSYS2 whose package list predates the rename calls the second package
`mingw-w64-ucrt-x86_64-openmp`.) On the tiny test model the tokens are the same
as the gcc build's, and it decodes 3.1x faster on a 4-core i7-7700HQ (500 to
1547 tok/s, a 72-token prompt in 20 ms instead of 67); on the full model the
issue measured 1.5x with a clang build that had LTO. LTO is off for clang here
(`LTO=1` needs LLVM's linker plugin), and the two compilers can round
differently, so a real checkpoint may pick another token where two are nearly
tied.

### Windows CUDA tier

The engine is MinGW-built (MSYS2 **UCRT64** shell: `MSYSTEM=UCRT64`; the plain
MSYS shell picks the cygwin gcc and fails on `getrusage`), while the CUDA
kernels must be built by nvcc + MSVC into a DLL that the engine loads at
runtime. Two flavours of the same source ship side by side and the loader
picks at start-up by GPU:

| DLL | build target | kernels | GPUs |
|---|---|---|---|
| `coli_cuda_dsv4_dg.dll` | `make cuda-dsv4-dg-dll` (from a vcvars64 shell; fetches the pinned DeepGEMM headers on first use) | DeepGEMM tensor-core prefill paths + generic kernels | compute capability 12.x (RTX 50-series) |
| `coli_cuda_dsv4.dll` | `make cuda-dsv4-dll CUDA_ARCH=portable` | generic CUDA kernels only (fp32 compute from fp8/fp4 decode) | any sm_80+ (RTX 30/40/50, A/H series) |
| `coli_cuda_dsv4.dll` | `make cuda-dsv4-dll CUDA_ARCH=portable-pre-ampere NO_TC=1`, CUDA <= 12.9 | the same generic kernels, plus sm_61/sm_70/sm_75 code (see [GPU coverage](#gpu-coverage)) | Pascal, Volta and Turing too (GTX 10/16, Titan V, V100, RTX 20) |

The release's Windows CUDA package (`colibri-<tag>-windows-x86_64-cuda.zip`)
carries both, built with `DSV4_TC=0`: that leaves out the opt-in cuBLASLt
MXFP8 path (`DSV4_CUDA_TC=1`), so the DLLs need only the `cudart64_12.dll`
shipped beside them and the NVIDIA driver, not cuBLASLt's hundreds of MB.
Unpacked next to the main archive's `deepseek_v4.exe`, the tier is on by
default (`DSV4_CUDA=0` turns it off). A DLL that is not in the engine's folder
and one whose own dependency is missing are told apart at start-up; Windows
reports both as error 126.

The DeepGEMM sm120 headers the DLL needs are not in the repository:
`c/tools/fetch_deepgemm.sh` checks out the community sm120 port of DeepGEMM
(MIT; upstream DeepGEMM has no sm120 kernels) plus its CUTLASS/CuTe submodule
(BSD-3) at a pinned commit into the gitignored `c/third_party/deepgemm/`,
verifies both commit ids, and applies `c/patches-deepgemm-sm120-msvc.patch`
(MSVC ignores `alignas(64)` on by-value TMA descriptors — the patch pads
them). `make cuda-dsv4-dg-dll` and `DEEPGEMM=1` run it on first build
(`make deepgemm-fetch` runs it alone; ~40 MB, git required);
`DEEPGEMM_HOME=<dir>` points at an existing tree instead and `DEEPGEMM_PIN`
bumps the commit. Attribution: `THIRD_PARTY_NOTICES.md`. Loader rules:
try `_dg` first, ask it whether device 0 fits (`dsv4_cuda_backend_arch_ok`),
otherwise load the generic DLL; `COLI_DSV4_DLL=<file name>` forces one from
the engine's folder (a relative path too), `COLI_DSV4_DLL=<absolute path>`
(`C:/x/coli_cuda_dsv4_dg.dll` or `C:\x\...`) loads that file, its CUDA runtime from beside it or PATH (never
the current directory). The start-up banner names the choice and the file:
`[DSV4 CUDA] backend=coli_cuda_dsv4_dg.dll (deepgemm-sm120) path=...`. Deploy = `deepseek_v4.exe` + both DLLs next to it.

### Linux HIP tier

```bash
cd c
make deepseek-v4 HIP=1 HIP_ARCH=gfx1102   # ROCM_HOME=/usr when ROCm is not in /opt/rocm
```

The same `backend_cuda_dsv4.cu`, compiled by `hipcc` (ROCm 6.3 or newer: the
OCP fp8 type in `<hip/hip_fp8.h>`) and linked into the engine like `CUDA=1`.
The cooperative fused-MoE kernel is CUDA-only and compiled out on HIP.
For an RDNA3 card (`HIP_ARCH=gfx11…`) the kernels are built as 64-lane waves
(`-mwavefrontsize64`, `HIP_WAVE64=1`): on a gfx1102 the decode's FP4 expert
group runs 37-39 % faster so, with the same results, and the GPU tier's
decode with `--vram 5` from 1.67 to 1.88 tok/s (+12.6 %, three runs per arm,
the same text; `docs/experiments/v4-hip-wave64-2026-11-19/`). `HIP_WAVE64=0`
builds 32-lane waves, the RDNA default; `HIP_ARCH=native` leaves it off.
`HIP_ARCH` takes a list as the other engines do (`HIP_ARCH="gfx1032 gfx1100"`, or with commas): one
`--offload-arch` per card, `native` the cards `rocm_agent_enumerator` lists, and a card without
matrix cores in the list (RDNA2, Vega) builds the binary without the rocWMMA kernels, as the
parent Makefile's `NO_WMMA_ARCHS` do.

### Linux CUDA tier

```bash
cd c
make -f Makefile.deepseek-v4 deepseek-v4 CUDA=1 CUDA_ARCH=portable   # generic kernels, any sm_80+
make -f Makefile.deepseek-v4 deepseek-v4 CUDA=1 DEEPGEMM=1           # DeepGEMM flavour, sm_120a only (fetches the pinned headers)
make -f Makefile.deepseek-v4 deepseek-v4 CUDA=1 CUDA_ARCH=sm_86 NO_TC=1   # toolkit older than 12.8
```

`CUDA_HOME` defaults to `/usr/local/cuda` (`CUDA_HOME=/usr/local/cuda-13.3`
to pick a versioned install). `CUDA_ARCH` is `native` (the local card),
`portable` (sm_80/86/89/90/120 + PTX) or one `sm_XX`; `DEEPGEMM=1` ignores it
and builds sm_120a only — the DeepGEMM kernels use block-scaled MMA PTX that
exists for no other target. `NO_TC=1` (`-DCOLI_DSV4_NO_TC`) compiles out the
opt-in cuBLASLt MXFP8 path (`DSV4_CUDA_TC=1`), whose block-scaling API needs
cuBLASLt ≥ 12.8; use it for CUDA 12.6 toolkits (Jetson JetPack). `libcuda`
is linked from the toolkit's `lib64/stubs` (driver installs and WSL2 ship
only `libcuda.so.1`), and the binary carries an rpath to `$(CUDA_HOME)/lib64`.

Verified on Ubuntu 22.04 under WSL2 (gcc 11, CUDA 13.3.1 + 12.6.85, RTX
5080): the CPU-only build (6 s), the generic fat binary, the DeepGEMM
binary and the 12.6 `NO_TC=1` object all compile; without the gate the 12.6
compile fails on exactly the four cuBLASLt 12.8 symbols. At run time both
CUDA binaries bring the tier up (`[DSV4 CUDA] device 0: ... sm_120`,
`v4_gpu tier=dense-matvec`) and generate; see [Validation](#validation) for
the WSL2 numbers.

There is no loader on Linux: one flavour is linked directly. A DeepGEMM
binary on a non-sm120 card logs `v4_gpu warning=backend ... does not support
device` and runs CPU-only. Host-slab pinning for expert uploads is
Windows-only for now (`VirtualQuery`); Linux uses pageable copies (correct,
slower refill).

## Run

Canonical serve line (Windows, PowerShell; the environment used for every
number below):

```powershell
$env:COLI_MODEL_MIRROR = "D:\models\DeepSeek-V4-Flash"   # optional second copy
$env:COLI_CUDA = "1"; $env:COLI_GPU = "0"; $env:CUDA_DENSE = "1"; $env:COLI_CUDA_PIPE = "2"
$env:COLI_CUDA_ATTN_BATCH = "1"; $env:COLI_CUDA_MOE_BATCH = "1"
$env:V4_MOE_REFILL_GROUP = "12"; $env:DSV4_CUDA_EXPERT_MIRRORS = "688"
$env:V4_LOADER_LANES = "3"   # GPU tier: 9-lane default tuned for the CPU path, see the env table
python ./coli serve --model C:\models\DeepSeek-V4-Flash --ram 32 --ctx 20000
```

`coli run|chat|web` take the same environment. On Windows a prompt with text
outside ASCII (Chinese, accented letters) does not survive the command line of
the engine run by hand: give it with `--prompt-file <UTF-8 file>`. `--ngen` is a ceiling, not a
target (answers end at EOS; an oversized ceiling is clamped to the context
with a stderr note). `CTX`/`--ctx` sets the context window.

On the HIP build the engine reads the GPU variables `coli` already exports,
the same names the other engines take on HIP too ([GPU_BACKENDS.md](../GPU_BACKENDS.md)):
`COLI_CUDA=0` (`--gpu none`) turns the native tier off, `COLI_GPUS` (`--gpu N`)
picks the device, and `CUDA_EXPERT_GB` (`--vram N`) is the VRAM the engine may
use: the expert mirrors grow until the card has that much less free than it
had at open, and never below the engine's own reserve (an explicit
`DSV4_CUDA_VRAM_RESERVE_MB` is a floor too). The display server shares the
card, so leave it room: `--vram` is a cap on this process, not on the card, and
it caps the mirrors: the engine's working buffers (0.2 to 0.5 GiB measured) come
on top. On an 8 GB card with a desktop that makes about 6 the practical
maximum; 7 left the card with 0.5 GiB free in a run and was stopped.

Below 10 GiB the dense/attention mirrors (6.2 GiB) are worth less on the card
than the same VRAM as expert mirrors, so on an 8 GB card they stay in RAM.
A long prompt is then prefilled on the CPU.

What the knobs do (full table in [Environment reference](#environment-reference-v4-engine)):
`COLI_CUDA_ATTN_BATCH=1` puts the batched prefill attention block on the GPU
(compressor/indexer projections, sparse attention on a persistent device KV
ring, wo, mHC) and enables the GPU decode attention/indexer paths;
`COLI_CUDA_MOE_BATCH=1` runs prefill MoE on a transient VRAM expert bank
(route-aware refill, expert-grouped GEMM); `DSV4_CUDA_EXPERT_MIRRORS` is the
decode-side VRAM expert cache; `V4_MOE_REFILL_GROUP` the refill lookup width.
All default to CPU-safe values when unset; the GPU tier itself is on when the
DLL loads (`DSV4_CUDA=0` disables it). A GGUF on the CUDA expert tier
(`COLI_CUDA=1`) is the exception: its dense matrices are already on the card
(`COLI_CUDA_DENSE`), so the batched attention is on there unless
`COLI_CUDA_ATTN_BATCH=0`; a layer without the FP8 `wq_a` mirror takes the
device the engine opened.

## VRAM budget and per-card settings

What the tier keeps in VRAM (measured on a 16 GB RTX 5080): dense/attention
mirrors **6.3 GB** (needed for GPU attention and the GPU dense matvecs in
decode), the transient prefill expert bank (`COLI_CUDA_MOE_BATCH`, freed when
decode starts; 12.75 MiB per slot, 13.5 MiB on DeepGEMM builds: **3.2 GiB**
for 256 experts, 3.4 GiB on DeepGEMM), attention/KV/work buffers **~0.5 GB**,
and the rest as decode expert mirrors at **12.75 MiB each** (gate, up and
down in fp4 with their scales).
`DSV4_CUDA_EXPERT_MIRRORS` is only an upper bound (default 4096): the cache
grows while at least `DSV4_CUDA_VRAM_RESERVE_MB` stays free, so free VRAM
sizes it at run time — you normally do not need to set it. Decode is
disk-bound, so more mirrors help in proportion to the hit rate they add
(~11 000 experts total; 600 mirrors ≈ 5 %); more RAM (`--ram`) buys more than
more VRAM.

The default reserve is 600 MiB without the bank. With `COLI_CUDA_MOE_BATCH=1`
it is sized from the model's bank at engine open, so the next large prefill
still finds room for it after decode has filled the card: 600 MiB + the bank
(two banks with `COLI_CUDA_MOE_DOUBLE=1`, back to one once its prefetch has
turned itself off; a second bank that did not fit is retried by the next
prefill, so its room stays reserved) + 64 mirrors, because free VRAM is
re-read only every 64 misses. That is 4681 MiB for 256 experts on generic
builds, 4873 on DeepGEMM and 3100 for a 132-expert checkpoint (7945, 8329 and
4783 with the second bank); the engine logs it as `v4_gpu mirror-reserve=`.
Below 32 live mirrors the default keeps only 600 MiB free, so a card too small
for the bank still decodes from a working mirror set (the bank then falls back
to the CPU union). An explicit `DSV4_CUDA_VRAM_RESERVE_MB` is used as given.
It and the 600 MiB default without the bank carry no probe margin, so from 8
live mirrors on the cache counts the mirrors it has added since the last read
of free VRAM against that read and stops at the reserve instead of
overshooting it by up to 64 mirrors. The first 8 may still overshoot it by
about 100 MiB, so a reserve just under the free VRAM leaves a mirror set the
cache can recycle. The bank-sized default already counts those 64 mirrors in
its reserve; below 32 live mirrors it may still grow up to 64 mirrors past its
600 MiB between two reads. A failed mirror upload counts as a full card until
the next read.

`V4_BANK_MAKE_ROOM=1` (opt-in) turns that order around. The cache keeps only
the 600 MiB headroom free and grows into the bank's room while a decode runs;
where a prompt creates a bank, the least recently used mirrors of that
device's caches are released until the bank and the headroom are free
(`v4_gpu mirror-cache: released N decode mirrors for the prompt's expert bank`),
and the cache grows again once decode starts. A prompt too short for the bank
creates none and releases nothing, so a chat's short turns keep their mirrors.
A resident table, a cache on another device (a layer placed elsewhere, the
peer pool) and unified memory are not touched, and an explicit
`DSV4_CUDA_VRAM_RESERVE_MB` still sets the reserve. It matters on a card where
the bank-sized reserve leaves few mirrors. On the 16 GB RTX 5080 with
`COLI_CUDA_MOE_DOUBLE=1` that reserve is 8329 MiB and the cache stays at its
32-mirror minimum, so every routed expert of every token is an upload:

| 3,278-token prompt, 36 tokens, `--memory-gb 16`, three runs, medians | 35 tokens after the first (s) | MoE per token (ms) | tok/s |
|---|---|---|---|
| unset | 22.83 | 530.4 | 1.533 |
| `V4_BANK_MAKE_ROOM=1` | 21.39 | 488.5 | 1.636 (+6.7 %) |

Three such prompts in a row on one serve engine (`DSV4_CUDA_HEAD=0`, one run
per row): with the switch on, the second and third prompt each released 528
mirrors (278 for the first bank, 250 for the second), both banks were created,
no allocation failed, and each turn printed the text it prints with the switch
unset.

| turn | unset: first token (s), 35 tokens (s) | `V4_BANK_MAKE_ROOM=1` |
|---|---|---|
| 1 | 67.5, 24.6 | 66.8, 23.7 |
| 2 | 63.4, 24.9 | 64.0, 24.1 |
| 3 | 63.4, 24.0 | 64.3, 23.1 |

The record is in `docs/experiments/v4-bank-make-room-2026-11-12/`.

| VRAM | dense mirrors | prefill bank | recommended env | expected |
|---|---|---|---|---|
| 6 GB | no (6.3 GB does not fit) | yes (3.2 GiB) | `CUDA_DENSE=0 COLI_CUDA_MOE_BATCH=1 COLI_CUDA_ATTN_BATCH=0` | GPU MoE prefill (generic kernels on non-RTX50), CPU attention/decode; ~90 mirrors between prefills |
| 8 GB | yes | no (~0.9 GiB left) | `CUDA_DENSE=1 COLI_CUDA_ATTN_BATCH=1 COLI_CUDA_MOE_BATCH=0` | GPU attention + GPU decode dense; MoE prefill on the CPU union; ~25 mirrors |
| 8 GB (HIP build) | no (stays in RAM) | no | the HIP default (`--vram N` pins the budget) | decode dense in RAM, ~530–549 mirrors; prefill on the CPU |
| 10–12 GB | yes | 12 GB: yes (tight); 10 GB: only a pruned checkpoint's smaller bank on generic builds | `CUDA_DENSE=1 COLI_CUDA_ATTN_BATCH=1 COLI_CUDA_MOE_BATCH=1` | full GPU prefill; 12 GB: the 32-mirror minimum beside a 256-expert bank's reserve (~350 mirrors with `COLI_CUDA_MOE_BATCH=0`), ~150 beside a 132-expert one; 10 GB: the 32-mirror minimum beside a 132-expert bank (256 experts: `COLI_CUDA_MOE_BATCH=0`, ~190 mirrors) |
| 16 GB (this box) | yes | yes | the canonical line above (mirror cap can be left unset) | ~330 mirrors; the numbers in this document predate the bank-sized reserve (the fixed 2800 MiB default left more mirrors, but too little room for the bank once decode had filled the card) |
| 24 GB | yes | yes | canonical | ~1 000 mirrors (~9 %) |
| 32 GB | yes | yes | canonical | ~1 600 mirrors (~15 %); raise `--ram` first if RAM allows |

Mirror counts are estimates for a card of N × 1024 MiB and a 256-expert model
unless noted (DeepGEMM bank on RTX 50, generic elsewhere): free VRAM after the
dense mirrors (6.3 GiB; none in the 6 GB row) and ~0.8 GiB of CUDA context and
attention/KV buffers (~0.3 GiB with CPU attention), minus the default reserve,
divided by 12.75 MiB. `COLI_CUDA_MOE_DOUBLE=1` reserves one more bank (~260
mirrors fewer for 256 experts).

On non-Blackwell cards the generic DLL is selected automatically (fp32
kernels): same settings, prefill roughly 2–3× slower than the DeepGEMM
numbers, still far ahead of CPU.

**Give it RAM.** 43 × 256 routed experts are ~137 GiB on disk and a token
touches 301 of them, so the expert cache hit rate is what sets tok/s: `--ram`
is the single most valuable knob, and it changes speed only, never output.

A serve reads the cache full before it says ready: with RAM for every expert the
first request runs at the warm speed instead of climbing as the cache fills one
miss at a time (#2109), and the start takes as long as the disk needs to read
the cache. `COLI_V4_PREWARM=0` starts with it empty.

Two opt-in GPU levers are looking for community numbers, both default off and
byte-identical when unset: `DSV4_HYBRID=1` splits VRAM-tier misses between the
GPU fill branch and the CPU branch using bandwidths measured at runtime, and
`COLI_CUDA_MOE_DOUBLE=1` (on top of `COLI_CUDA_MOE_BATCH=1`) prefetches the next
layer's full expert set into a second VRAM bank while the current layer
computes, falling back to the single bank when VRAM is short.

### A decode mirror as two runs (`V4_MIRROR_BLOCK`, opt-in)

A mirror in the per-device cache is three FP4 tensors (gate, up, down), each
with a weight and a scale allocation: an upload, or a recycle in place, is six
copies. The host record already keeps an expert's three scale tensors together
and its three weight tensors together. `V4_MIRROR_BLOCK=1` gives a mirror one
weight run and one scale run on the device, laid out as the record has them,
and fills it with two copies. To everything that reads it (the expert group,
the peer pool, the resident route) the entry is still three tensors; the cache,
its growth guard, its LRU and its recycle in place are unchanged. An expert
whose host tensors are not two contiguous runs, or whose weights would not
start on a 16-byte offset inside the run, takes the three-tensor mirror in the
same cache, and so does every expert under a DLL without the new exports. The
exit line `v4_gpu mirror-block device= made= refills= three-tensor=` counts
them. `V4_MIRROR_BLOCK_VERIFY=1` reads every fill back from the device and
compares it with the host bytes (`verified= mismatches=` on the same line;
slow, a diagnostic).

Measured on the RTX 5080 (3,278-token prompt, 36 tokens, `--memory-gb 16`,
`COLI_CUDA_MOE_BATCH=1 COLI_CUDA_MOE_DOUBLE=1`, three runs per row, medians;
the text is the same in every run):

| mirror reserve | mirrors | fills in the run | unset: 35 tokens (s), MoE (ms/token) | `V4_MIRROR_BLOCK=1` |
|---|---|---|---|---|
| the default (8329 MiB with two banks) | 32 | 8,998 | 22.84, 529.9 | 22.91, 532.2 |
| `DSV4_CUDA_VRAM_RESERVE_MB=600` | 440 | 5,164 | 21.42, 489.2 | 21.05, 478.9 (+1.7 % tok/s) |

With the default reserve the cache stays at its 32-mirror minimum on this card,
every routed expert is an upload, and the two-copy mirror changes nothing that
the timing can see. With room to grow it is 10 ms per token. The verifier read
5,618 fills back with no difference. The record is in
`docs/experiments/v4-mirror-block-2026-11-12/`.

### The decode mirror uploads on an uploader thread (`V4_UPLOAD_THREAD`, opt-in)

A decode step reads its routed experts on the loader lanes and attaches each
one to the mirror cache before it starts that lane's next read. A recycled
mirror is the three tensors' copies and a wait for them on the compute stream,
on the thread that feeds the lanes, so every upload delays a read.

`V4_UPLOAD_THREAD=1` hands the expert to one uploader thread and starts the
next read at once. The thread runs the same attach as the step would (the same
caches, growth guard, LRU and recycle in place, the peer pool included), one
expert at a time. Its copies go on the device's second stream and are only
enqueued. When the step's reads are in, it joins the thread, records an event
behind the copies and makes the compute stream wait for it, so the expert group
runs after the copies on the device and the host waits for no transfer. Before
the step releases the experts' leases it waits for the second stream.

- `V4_UPLOAD_FENCE=0` keeps the thread and has it drain the second stream after
  each mirror, with no event.
- A backend without `dsv4_cuda_upload_fence` (an older DLL) is asked once; the
  uploader then copies on the compute stream and drains it, as the attach on the
  generation thread does.
- A new mirror, while the cache still grows, is a synchronous upload in every
  mode. `DSV4_HYBRID=1` keeps its own uploads.
- The step makes no backend call between its first hand-over and the join, so
  the backend is still entered by one thread at a time.

The exit line `v4_gpu uploader: jobs= attached= avg= ms copies= fences=
fence-drains=` counts the experts handed over (hits included), the time per
expert on the thread, where the copies went, and the events recorded
(`fence-drains` are events that failed and were replaced by a wait).

Measured on the RTX 5080 (3,278-token prompt, 36 tokens, `--memory-gb 16`,
`COLI_CUDA_MOE_BATCH=1 COLI_CUDA_MOE_DOUBLE=1`, three interleaved runs per
cell, medians: seconds for the 35 tokens after the first, routed-expert ms per
token; the text is the same in all fifteen runs):

| mirror reserve | unset | `V4_UPLOAD_THREAD=1` | with `V4_UPLOAD_FENCE=0` |
|---|---|---|---|
| the default (8329 MiB with two banks) | 22.98, 533.8 | 21.62, 494.9 (+6.3 % tok/s) | not run |
| `DSV4_CUDA_VRAM_RESERVE_MB=600` | 21.49, 490.4 | 20.34, 458.0 (+5.6 % tok/s) | 20.56, 464.2 (+4.5 % tok/s) |

The uploader spent 0.78 ms per expert at the default reserve, where every
routed expert is an upload, and 0.53 ms at 600 MiB. With the event the three
runs took 20.31 to 20.66 s and with the drain 20.19 to 20.61 s: these runs do
not separate the two. Not measured: a second card, the peer pool, Linux. The
record is in `docs/experiments/v4-upload-thread-2026-11-12/`.

### A read copied to its mirror as it lands (`V4_UPLOAD_PIECES`, opt-in)

With the uploader thread, a mirror's copies start when its expert's read is
complete: the link to the card is idle under the read and busy after it.
`V4_UPLOAD_PIECES=N` has a decode lane reserve the mirror before its read; the
store reads the record in N pieces and reports each as it lands, and the piece
is copied to its place in the mirror at once, on the device's second stream.
When the last piece is in, the mirror is its expert's and the step finds it
there: nothing is left to upload. `N=1` is the whole record once it is in.

It needs the uploader thread with its copies fenced (`V4_UPLOAD_THREAD=1`,
`V4_UPLOAD_FENCE` not `0`), two-run mirrors (`V4_MIRROR_BLOCK=1`), the record
where its read lands (`V4_SLAB_SHIFT`, the default), and a mirror cache that
recycles: while the cache still grows, and for any expert these do not hold
for, the read goes the usual way and the uploader attaches it. A read that
fails, or ends short of the whole record, leaves the reserved mirror empty and
the expert takes the usual path. On Windows every piece's read is in flight at
once; elsewhere the pieces are read one after the other.

The exit line `v4_gpu pieces: reserved= mirrored= abandoned= copies=
verified= mismatches=` counts them; `V4_MIRROR_BLOCK_VERIFY=1` reads every
mirror filled this way back and compares it with the host bytes.

Measured on an RTX 5080 (3,278-token prompt, 36 tokens, `--memory-gb 16`,
`V4_BANK_MAKE_ROOM=1 V4_UPLOAD_THREAD=1 V4_MIRROR_BLOCK=1` in every cell,
three interleaved runs per cell, medians: seconds for the 35 tokens after the
first; the text is the same in every run of a system):

| `V4_UPLOAD_PIECES` | Linux (Ryzen 9 3900X, 94 GiB) | Windows 11 (Ryzen 9 5950X, 32 GB) |
|---|---|---|
| unset | 12.54 | 17.25 |
| `1` | 12.47 (+0.5 % tok/s) | 16.51 (+4.5 %) |
| `2` | 12.28 (+2.1 %) | 15.84 (+8.9 %) |
| `3` | 12.50 (+0.3 %) | 15.95 (+8.1 %) |
| `4` | 12.99 (-3.5 %) | 16.54 (+7.0 %, an earlier set of runs) |

Two pieces is the best on both, and it is worth much less on Linux, where an
upload costs the thread that makes it far less to begin with. The Linux column
was measured at this change; the Windows column on 2026-11-13 at a local merge
of dev with this change, before it was rebased. On Linux with `--memory-gb 80`
from a cold start, 13.96 s against 13.92 s: no difference. The verifier read
4,231 mirrors back on Linux and 4,305 on Windows with no difference.
Re-checked on dev b1f53353 after the rebase, with dev's other merged switches
on (`V4_LAYER_FUSED`, `DSV4_CUDA_MOE_FUSED6`, `V4_IDX_FAST`), four alternated
runs per arm: 9.37 s unset, 9.23 s with two pieces (+1.6 % tok/s), the same
text; the verifier read 4,066 piece-filled mirrors back, no difference. The
record is in `docs/experiments/v4-upload-pieces-2026-11-16/`.

### Expert-pruned checkpoints (REAP) and the generic kernels

Expert-pruned checkpoints such as `puwaer/DeepSeek-V4-Flash-0731-reap-150b`
(132 routed experts instead of 256) use the batched prefill MoE path too: the
CPU router picks their experts (tokens in parallel, bit-identical to the CPU
union; Vulkan builds take the chunk's gate logits from one device call, as the
union does) because the GPU top-6 kernel assumes 256 logits, and on generic
(non-DeepGEMM) builds the bank is sized to the model's expert count
(132 slots, 1683 MiB, instead of 256 slots, 3264 MiB). DeepGEMM builds keep a
256-slot bank.

The generic kernels themselves got two bit-identical rewrites (same operands
in the same order for every output; `_VERIFY=1` runs old and new side by side,
keeps the old kernel's results and counts mismatching bits; it does that even
when the switch below is `0`, and says so once at startup):

- `DSV4_MOE_EXPERT_MAJOR` (1): the routed experts run expert-major — one warp
  per expert row walks every token of the chunk that picked that expert, so
  each expert's weights are read once per chunk instead of once per route.
  It takes 2 routes per pass while the chunk averages fewer than 4 routes per
  routed expert (small prompts, tail chunks) and 4 otherwise.
- `DSV4_MM_WARP` (auto): warp-per-row dense batch matmul for fp8 shapes whose
  I is a multiple of 256: short rows only (I ≤ 1024, e.g. `attn.wq_b`; unset,
  empty or `auto`), all of them with `1`, none with `0`. Against the old
  kernel it also measured faster for I = 2048 (~0.8× the time on the
  shared-expert w2, 4096×2048), but slower for I = 4096 (~1.1×) and I = 8192
  (~1.65×).

Measured on 2× RTX 3090 (one used; sm_86, CUDA 12.0 `NO_TC=1`), Ryzen 9 9950X3D,
62 GB RAM (`--ram 40`), one SN850X, REAP 150B, greedy, `--ctx 8192`, a fresh
server per run (the model's `.coli_usage` was empty, so the serve prewarm read
nothing), medians of three runs per cell, against upstream dev 736a0682:

| prompt | CPU union | GPU batch | + `COLI_CUDA_MOE_DOUBLE=1` |
|---|---|---|---|
| 1,992 tokens | 130.2 s | 76.8 s (1.70×) | **64.1 s** (2.03×) |
| 3,005 tokens | 205.9 s | 111.0 s (1.86×) | **97.8 s** (2.10×) |

The kernels' share, measured earlier on 7b55a9b3 (before upstream's faster CPU
decode kernels, #2069, and the serve prewarm, #2109), one run per cell:

| prompt | CPU union (before) | GPU batch, per-route kernels | + expert-major + warp dense | + `COLI_CUDA_MOE_DOUBLE=1` |
|---|---|---|---|---|
| 1,992 tokens | 220.5 s | 125.4 s | 79.7 s | **69.1 s** |
| ~3,000 tokens | 334.4 s\* | 183.5 s | 118.2 s | **105.8 s** |

\* Not measured on upstream: this request ran on the CPU union of a patched
build whose bank had failed to allocate, at upstream's per-token rate
(0.111 s/token, as in the 1,992-token cell).

Answers were identical to the CPU union in every run here. That is not
guaranteed for every prompt: the routing is the same, but the GPU and CPU
expert arithmetic is not bit-identical, so a near-tie can flip a token. Decode (disk-bound) is
unchanged after short prompts, which stay below `COLI_CUDA_MOE_BATCH_MIN` and
never use the bank, but after these two GPU-batch prefills it measured slower
than after a CPU-union prefill: the 24-token answer to the 1,992-token prompt
at 2.18 tok/s instead of 2.42 (~10 %), the answer to the ~3,000-token prompt
at ~2.75 instead of 2.85 (~3 %). Those runs predate the bank keeping the RAM
expert store's routing books. Measured again on one binary and one VRAM
reserve, with the same answer text after either prefill, the 1,992-token case
was 7.4 % slower (2.13 vs 2.30 tok/s), and the cause was the store's books: the
bank reads each routed expert once per layer per prompt and those reads were
all the store counted, so decode started with every RAM-resident expert at
usage 1, the pins ranked by expert id and only 7-9 of 16 pins active, and took
~57 % more RAM-cache misses, most of them in its first ten tokens. The bank now
counts each chunk's routed union as the CPU union's lookups do (usage, the pin
ramp, repins, the `.coli_usage` history) and keeps the members already in RAM
recent, without extra reads. Measured again on the series with and without that
change (the same answer text, five cold runs each), decode after the 1,992-token
bank prefill went from 2.13 to 2.26 tok/s (+6.3 %, medians), against 2.30 after
a CPU-union prefill: 67 % (means) to 79 % (medians) of the gap recovered. The
bank prefill takes as long as before: 82 s to the first token with or without
the change, against 216 s for the CPU union (medians of these later runs, so
not quite the table's single-run times). The rest of the gap sits in the first
~5 decode tokens and comes from which experts are resident at decode start. For
one, the bank reads each routed expert once per layer, so a member the RAM cache
evicted earlier in the layer is not read back as the CPU union's per-chunk
lookups read it. The books also decide which experts a later request's prefill
(or a long prompt's later segments) finds in RAM, so a table cell whose request
followed another may move as well; that has not been measured.
On 736a0682 (the medians above), decode after the bank prefill was 3.2 %
(1,992 tokens) and 1.6 % (3,005) behind decode after the CPU union's; the
bank's share of the VRAM reserve (below) leaves room for fewer decode mirrors.

With `COLI_CUDA_MOE_DOUBLE=1` the default VRAM
reserve also covers the prefetch bank (one more bank: +1683 MiB for this
132-expert model, +3264 MiB for 256 experts), so it still allocates after
decode has grown its mirror cache; the mirrors that room holds back cost some
decode speed, and the reserve drops back to one bank once the prefetch has
turned itself off (`moe-double=off`).

### A decode token's attention on the device (`V4_LAYER_FUSED`)

Opt-in (`V4_LAYER_FUSED=1`). A decode token's attention layer, as the
engine runs it without the switch, is several device round trips with host
arithmetic between them: the projections one by one, the compressor and
indexer steps on the host, the selection's scores downloaded and ranked on
the host, the cached sparse attention, then the output projection. Under
WDDM each round trip costs more than the kernels it launches. With the
switch on the layer is one round trip:

- the token's six projections (`wq_a`, `wkv`, the two compressors' and
  the indexer's pairs) from one upload of the hidden state;
- the query's norm and RoPE, the key row's norm, RoPE and FP8
  quantize-dequantize, and the row entered into the device KV ring;
- on a token that emits a compressed row, the row pooled from a device
  mirror of the compressor state (`V4_LAYER_FUSED_EMIT`);
- the indexer's query, its scores over the resident keys and the top-k,
  as a bitonic rank with the host's tie order;
- the cached sparse attention over the selected rows, inverse RoPE and
  the grouped output projection.

The whole sequence is captured as a CUDA graph per layer
(`DSV4_LF_GRAPH`), so a token replays 43 graphs. A token the fused layer
does not take (a refusal, a layer without mirrors) falls back to the
chained forms it is built from (`V4_WO_CHAIN`, `V4_DECODE_PROJ6`), and
from those to the paths the engine had before.

Every step keeps the CPU reference's order of operations, including which
products are fused, so the results are the CPU's bit for bit.
`V4_LAYER_FUSED_VERIFY=1` runs the fused layer into side buffers beside
the usual path and counts differing words per call (`lfverify`);
`DSV4_WO_VERIFY=1` does the same for the chained tail (`woverify`).

With the switch unset nothing changes: the new entry points are not
called, and the kernels the existing entry points would otherwise pick up
(the warp matvecs `DSV4_MV_WARP`, the cached sparse attention's second
form `DSV4_SATTN_V2`, the coalesced indexer reads `DSV4_IDX_COAL`,
`DSV4_IDX_TILE`) default to off. Each sub-switch has its own variable,
which wins when set; unset, it follows `V4_LAYER_FUSED`.

VRAM: the fused layer reads the plain bf16 compressor mirrors and its own
resident indexer weights, so with it on the packed compressor copies
(`DSV4_CUDA_COMPRESSOR`) and the resident indexer mirrors
(`DSV4_CUDA_RESIDENT_INDEXER`) default to off: 769 MiB on V4 Flash that
would be held unread. On a 16 GB card that is also what the prompt was
short of: its attention then stays on the device.

Measured on an RTX 5080 16 GB (Ryzen 9 5950X, Windows 11, `--memory-gb
16`, V4 Flash, a 3,278-token prompt, 36 tokens, greedy, the same text in
every run, three runs per setting): `decprof` attention 81.6 -> 20.1 ms
per token, the 35 tokens after the first 22.81 -> 20.52 s, and 85.0 ->
63.2 s to the first token (the 556 allocation failures of the prompt
gone). Both verifiers clean over 1,505 calls each. The record is in
`docs/experiments/v4-decode-attention-fused-2026-11-12/`.

### Decode on two GPUs (peer mirror pool) and VRAM-first lookups

Decode mirrors routed experts in VRAM, but a mirror used to be an upload
cache only: every routed expert was still fetched from the RAM expert store
(and the SSD on a miss) before its mirror was found. Two opt-in levers turn
VRAM into a real tier:

- `V4_GPU_RESIDENT_FIRST=1`: an expert already mirrored in VRAM is computed
  from the mirror without asking the store. The store still records the
  routing (the `.coli_usage` history, the chat's expert map), and its
  RAM pin ranking leaves mirrored experts out, so their RAM slots are no
  longer pinned or refreshed, age out of the LRU, and the RAM tier holds
  experts that are not in VRAM. A routing served from VRAM is not a store
  request: the hit rate in `DONE`/`PROF` is then the RAM hit rate of the
  experts the store was asked for. If a token cannot use the fused GPU path
  after all (an attach failed: a failed upload, or a rows16-packed RAM slot),
  its mirrored experts are read from the store through the loader lanes and
  the token runs on the CPU, as without the switch.
- `DSV4_CUDA_PEER_DEVICE=N`: a second mirror pool on GPU N (needs peer
  access, e.g. NVLink). By default (`DSV4_CUDA_PEER_COMPUTE=1`) the fused
  decode MoE runs the experts mirrored there ON that GPU: the token's input
  is copied over P2P, the same kernels run on local weights, and each
  expert's output row is written into the primary GPU's reduce buffer.
  Results are bit-identical to computing every expert on one GPU; peer
  compute needs both GPUs at the same SM version (the same machine code).
  Mirrors are read in place over P2P from the other card only with
  `DSV4_CUDA_PEER_COMPUTE=0`, with `DSV4_CUDA_BATCHED=0` (kernels launched
  expert by expert on the primary GPU; `DSV4_CUDA_PEER_COMPUTE` has no effect
  there), with GPUs of different SM versions, and when the fused MoE cannot
  take the token (no GPU mirror of the shared expert, which is always the
  case for a GGUF checkpoint, or a refused call) and the expert-group
  fallback computes it. The `v4_gpu peer-mirrors ... mode=` line at startup
  says which (`compute` or `p2p-read`); for a GGUF it says `compute`, but
  decode reads the pool over P2P.

GPU N is checked before anything is set up on it (a `DSV4_CUDA_PEER_MIRRORS`
of 8 or more, a visible device other than the primary that no earlier peer
failure in the process has latched off, peer access both ways, and on both
GPUs, the primary's first, an architecture and kernel image the build runs);
when a check fails, GPU N is left untouched, decode runs without it, and the
`peer mirror pool off:` warning gives the reason and, for a missing kernel
image, the build to use (a `CUDA_ARCH`, or the generic build for a DeepGEMM
binary; a GPU that is full or taken by an exclusive-process job is reported
as such). If the two-GPU init fails after the checks passed, GPU N's context
is dropped again and decode retries on the primary alone. A miss grows the
primary cache, then the pool, and once neither can grow recycles the older of
the two LRU mirrors; a cache with fewer than 8 live mirrors (a nearly full
card, `DSV4_CUDA_PEER_RESERVE_MB` above its free VRAM) is never recycled, so
a starved pool only adds mirrors and never sends an expert to the CPU that
the primary cache would have taken. A CUDA failure on the peer during decode
latches it off for the rest of the run, with one
`[DSV4 CUDA] peer device N failed in the decode MoE (...)` line. The token in
flight is recomputed on the primary GPU, or on the CPU from host copies when
the peer no longer answers, and the pool's mirrors count as misses from then
on. That holds for an error the devices survive (an allocation or launch
failure). A kernel fault (launch failure, illegal address, trap) is sticky,
and with peer access between the GPUs it takes the primary's context with it
too: measured on two RTX 3090s with NVLink, a `__trap()` on the peer left
device 0's next calls failing, whether device 0's stream or the host waited
for the peer. So a sticky error anywhere in the backend latches CUDA off for
the whole process, with one `[DSV4 CUDA] ...: CUDA is lost for this process`
line: every backend call is refused from then on without touching CUDA, the
token in flight and every later one take host copies (the CPU paths, as
without `CUDA=1`), and the server keeps answering, more slowly, until it is
restarted. The latch covers peer compute (`mode=compute`); a peer that stops
answering without reporting an error is not detected. The pool's VRAM on that
GPU is released only when the engine closes.

The peer card holds nothing but mirrors (no dense weights, no prefill bank),
at the same 12.75 MiB each. After ~0.3 GiB of CUDA context and the 1024 MiB
`DSV4_CUDA_PEER_RESERVE_MB`, a 24 GB card holds ~1 800 (~16 % of a
256-expert model's ~11 000 experts, ~32 % of a 132-expert one's 5 676), a
16 GB card ~1 200. `DSV4_CUDA_PEER_MIRRORS` (4096, i.e. 51 GiB) is only an
upper bound, like `DSV4_CUDA_EXPERT_MIRRORS`: free VRAM sizes the pool.

Both levers act where the MoE runs one token at a time, i.e. mainly the
ordinary decode step. Decode batches of more than one token (the verification
of speculative drafts, and the steps of a serve that decodes several
conversations together, `KV_SLOTS`) go through the expert union and use
neither (with the default `V4_EXPERT_UNION=1`; with `0` they run token by
token and use both). The RAM pin ranking still leaves mirrored experts out
on those paths and during prefill, as long as `V4_GPU_RESIDENT_FIRST=1` is
set. `DSV4_HYBRID=1` turns `V4_GPU_RESIDENT_FIRST` off and
uploads its split's experts into the primary cache only, so no peer pool is
set up there: GPU N is left untouched, and a warning says so.

Measured on the REAP 150B setup above (2× RTX 3090 with an NVLink bridge,
`--ram 40`, six 300-token answers per run, greedy), with `COLI_CUDA_MOE_BATCH=1`
set on every row, against upstream dev 736a0682: a fresh server per run, three
runs per row interleaved, medians of each run's mean decode tok/s. Every run
gave the same answers as dev's (compared in full).

| configuration | decode tok/s |
|---|---|
| upstream dev | 3.01 |
| this series, every switch off | 2.98 |
| + `V4_GPU_RESIDENT_FIRST=1` | 3.07 |
| + `DSV4_CUDA_PEER_DEVICE=1` (peer compute) | **4.29** |

The second row is below dev because, with `COLI_CUDA_MOE_BATCH=1`, GPU0's
mirror reserve keeps room for the prefill bank (3100 MiB for this model),
which dev does not reserve for a 132-expert model, so fewer decode mirrors fit;
a decode-only server can leave `COLI_CUDA_MOE_BATCH` unset or lower
`DSV4_CUDA_VRAM_RESERVE_MB`. `DSV4_CUDA_PEER_COMPUTE=0` (the peer mirrors read
in place over NVLink) was not measured on this base: in one earlier run per
row it landed between the VRAM-first and peer-compute rows.

Prefill is unchanged (it runs on the primary GPU's bank). On this box the
host→GPU uploads run at ~12 GB/s (PCIe 4.0 x8 per card), so an expert read
from the peer pool beats an upload from RAM by a wide margin.
`V4_SERVE_STATS_LOG=1` prints two lines per turn on stderr. `v4_serve_turn`
repeats the turn's `DONE`/`PROF` numbers: `decode_s` and `tok_s` are the
decode's, the hit rate and the expert and attention seconds cover the whole
turn, prefill included; `vram_first_hits_total` and `store_fetches_total` are
process totals of the decode's routed experts computed from VRAM without a
store lookup and fetched from the store. `v4_dec_moe` gives process totals of
the single-token decode MoE (decode forwards only: prefill chunks, batched
speculative verify and the `KV_SLOTS` multiplexed decode are not counted):
token-layers (`calls`), their wall time from routing on, the wait for store
fetches, the VRAM attach time and the mirror `uploads` it caused, and the
fused GPU compute.

### Hot experts on the card, the rest on the CPU (`V4_HOT_SPLIT`, on below 10 GiB on HIP)

On a card that holds few experts the GPU tier can decode slower than the CPU
alone. With `--vram 5` on an 8 GB RX 7600M XT (PCIe 4.0 x8) about four in five
routed experts miss VRAM, and uploading one (1.0 ms for its 12.75 MiB) costs
more than computing it on a 16-core CPU (about 0.8 ms): the card mostly waits
for the bus. `V4_HOT_SPLIT` uses the card for the experts decode picks most
and the CPU for the rest, at the same time:

- as soon as a layer has routed, the token's experts mirrored in VRAM start on
  the GPU on a helper thread and are not read from the store; the CPU computes
  the shared expert and the other experts meanwhile, then the sums are added;
- a miss is never uploaded to be used now. After the layer at most one of the
  experts the CPU computed joins the cache: the most used one, into free room,
  or over the least used mirror of another layer when it was used at least
  twice as often. Use counts are halved about every 64 tokens, so a change of
  subject can change what VRAM holds;
- on HIP the mirror count is fixed from `--vram` (minus the exact head and 256
  MiB for the runtime) rather than from the free VRAM of the moment: which
  experts run where decides the low bits of the sums, and the same prompt then
  gives the same text from run to run, within `--vram`;
- the hyper-connection team stays whole (`V4_HC_TEAM` unset acts as `0`): the
  CPU works through every layer.

It needs the shared experts in RAM, as the GPU tier keeps them below 10 GiB of
`--vram`; with them on the card the switch does nothing. On a HIP build with
one card the placement turns it on there by itself (`v4_gpu hot-split=on` on
stderr), not for a GGUF, whose experts are not mirrored; `V4_HOT_SPLIT=0`
keeps the plain GPU tier, and `1` asks for the split on a CUDA build, where it
was not measured. Like
`V4_GPU_RESIDENT_FIRST` it acts on the one-token decode MoE. The GPU and CPU
expert arithmetic are not bit-identical (see above), so a text can differ from
a CPU run's in its later tokens.

Measured on a Ryzen 9 7945HX (16 cores) with 62 GB RAM and an RX 7600M XT
8 GB (gfx1102, PCIe 4.0 x8), DeepSeek V4 Flash REAP 150B, `--vram 5`, 200
greedy tokens of a counting prompt, one binary (hipcc's default 32-lane
waves), three alternating runs per row
(`docs/experiments/v4-hot-split-2026-11-19/`):

| configuration | decode tok/s |
|---|---|
| GPU tier, `V4_HOT_SPLIT=0` | 1.66 |
| CPU only, `COLI_CUDA=0` | 3.14 |
| GPU tier, `V4_HOT_SPLIT=1` (302 mirrors) | **3.41** |

The counting answer was the same text in all nine runs; about half the
expert computations ran on the card. Built with 64-lane waves (`-mwavefrontsize64`)
the split reached 3.65 tok/s. VRAM held at 5045 MiB under `--vram 5` (4013
MiB at 4, 6065 at 6, 7043 at 7). On an essay prompt the split was 9-10 %
faster than the CPU (64-lane waves), and its text, the same from run to run,
differed from the CPU's in later tokens.

With the switch unset (on by itself), the same machine and prompt, one binary,
three alternating runs per arm (`docs/experiments/v4-hot-split-auto-2026-11-20/`;
about 3 GiB less RAM free than the day before, so every row is a little
lower):

| `--vram` | `V4_HOT_SPLIT=0` | unset (split) | mirrors | VRAM peak, MiB |
|---|---|---|---|---|
| 4 | 1.51 | **3.35** | 221 | 4013 |
| 5 | | 3.26 (one run) | 302 | 5045 |
| 6 | 1.64 | **3.29** | 382 | 6065 |
| 7 | does not fit | 3.25 | 462 | 7064 |
| CPU only, `COLI_CUDA=0` | 3.09 | | | |

At `--vram 7` the plain tier peaks about 180 MiB above `--vram`, more than the
card had free beside the desktop (about 900 MiB). More mirrors move more of
the experts to the card (43 % at 4, 62 % at 7) without a faster decode. The
text was the same in all 22 runs.

### An expert record stays where its read landed (`V4_SLAB_SHIFT`, on)

A direct read of an expert lands a 4 KiB-aligned window of the file in the
expert's slab, and the record starts some bytes into that window. The reader
used to move the record to the slab's first byte after every read: 12.6 MB for
a V4 Flash expert, on the thread that read it. The slot now remembers where
the record sits and the tensor views point there; nothing is moved. For a
checkpoint that keeps an expert's scales and weights apart in the file, the
weights' window lands on the first page boundary past the scale run and the
scales are read to the slab's first byte, as before. Per-matrix and GGUF
records, buffered reads and a direct read that fell back are unchanged. A slab
holds 16 KiB past its record instead of 8. `V4_SLAB_SHIFT=0` restores the
move; the bytes are the same either way.

Measured on the RTX 5080 (3,278-token prompt, 36 tokens, `--memory-gb 16`,
`COLI_CUDA_MOE_BATCH=1 COLI_CUDA_MOE_DOUBLE=1`, three interleaved runs per
cell, medians; the text is the same in all twelve runs):

| mirror reserve | | `V4_SLAB_SHIFT=0` | on |
|---|---|---|---|
| the default (8329 MiB with two banks) | 35 tokens after the first (s) | 22.15 | 20.34 (+8.9 % tok/s) |
| | routed experts per token (ms) | 523.4 | 474.1 |
| | time to first token (s) | 65.1 | 58.5 |
| `DSV4_CUDA_VRAM_RESERVE_MB=600` | 35 tokens after the first (s) | 20.75 | 18.81 (+10.3 % tok/s) |
| | routed experts per token (ms) | 482.1 | 428.9 |
| | time to first token (s) | 64.9 | 58.7 |

The prompt gains too, a tenth of its time, because the bank refills read
experts through the same path. Not measured: a CPU-only run, Linux, a contiguous (FLOCK-packed)
checkpoint. The record is in `docs/experiments/v4-slab-shift-2026-11-13/`.

### A prompt's expert reads at the cold end of the RAM cache (`V4_RAM_PROMPT_COLD`, opt-in)

With `COLI_CUDA_MOE_BATCH=1 COLI_CUDA_MOE_DOUBLE=1` a prompt's expert bank reads
every routed expert of every layer once (the second bank prefetches the whole
next layer), in the same order on every prompt. The RAM expert cache keeps one
recency list per layer, and a layer has fewer slots than experts (133 of 256 at
`--ram 80` on a 94 GiB box). A sweep larger than the list, in a fixed order, is
the case recency handles worst: each read evicts an expert the same sweep needs
further on. Measured on the service below, one prompt read in six hit RAM (122
GB from disk per 3.3k-token turn, though RAM held half the experts), and the
sweep pushed out the experts decode had just used: decode then missed RAM about
1,550 times per turn.

With `V4_RAM_PROMPT_COLD=1`, a slot the bank reads into while a prompt is read
(from the request's start until the bank is released for decode) is linked at
the oldest end of its layer's list, so the next such read reuses it and the
rest of the cache stays as it was. The prompt hits whatever RAM holds; decode
finds what it used. Hits keep their recency touch; decode, the read-ahead
lanes and the CPU union's lookups (counted lookups) are unchanged. The bank
holds each view's lease until its upload, so a cold slot is never reused before
the bank has its copy. Only which slot a read reuses changes, never what is
read or computed: the replies are the same. Without the bank (a CPU build, or
`COLI_CUDA_MOE_BATCH` unset) nothing changes.

The policy was picked by replaying one service's RAM-cache events (every hit,
miss, victim, touch and pin set, recorded by a local trace build) against
candidates. The replay of plain recency reproduced the engine's misses within
a few per turn. Over five turns an oracle that knows the future misses 26,121
times on the prompts; this policy 26,400 (recency 45,425), with 2,175 decode
misses against recency's 7,776.

Measured on the RTX 5080 server (`coli serve --ram 80 --ctx 20000`, five
3,282-token turns per service, `max_tokens` 36, three services per arm
alternating, medians; the replies are the same in all twelve services). On
upstream dev with the merged switches (`V4_LAYER_FUSED`, `V4_MIRROR_BLOCK`,
`V4_BANK_MAKE_ROOM`, `V4_UPLOAD_THREAD`, `DSV4_CUDA_MOE_FUSED6`):

| turn | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| request (s), unset | 52.11 | 56.68 | 55.63 | 55.21 | 54.31 |
| request (s), `V4_RAM_PROMPT_COLD=1` | 50.77 | 53.17 | 53.46 | 52.94 | 53.33 |
| decode (s), unset | 10.06 | 8.01 | 7.42 | 7.05 | 6.53 |
| decode (s), `=1` | 9.77 | 5.12 | 5.24 | 5.00 | 5.35 |
| RAM hit rate of the turn, unset / `=1` | 49.5 / 69.1 % | 46.6 / 72.3 % | 46.6 / 72.3 % | 46.5 / 72.4 % | 46.7 / 71.5 % |

Decode on turns 2 to 5: 4.82 -> 6.87 tok/s (medians of twelve). The expert
disk seconds the engine reports per turn fall from about 19.8 to 10.4. Turn 1
starts from the cache the engine read before the first request, and gains least.
With a faster prompt path in front (the local deployment, same box, same
service), the requests take 31.23 26.83 25.12 24.11 23.10 s unset and 29.57
23.30 22.86 22.16 22.37 s with the switch; a counting build there logged prompt
reads from disk per turn falling from about 9,150 to 5,450 (122 to 73 GB) and
decode misses from about 1,550 to 220-436.

Not measured: a smaller `--ram` (fewer slots per layer, the same sweep),
prompts longer than a segment (each segment sweeps again), Windows, HIP. The
record is in `docs/experiments/v4-ram-prompt-cold-2026-11-18/`.

### A hash layer's router computes only its experts' gate scores (`V4_ROUTE_FORCED_ONLY`, opt-in)

The first three layers route by hash: a token's six experts come from the
token table (`ffn.gate.tid2eid`), and the router needs only those six experts'
gate scores for the weights. It computed all 256 gate dot products per token
anyway, on the CPU (the prompt's GPU router serves only the score-routed
layers): about 10 ms per 128-token prompt chunk on a hash layer, against about
0.5 ms on the others. With `V4_ROUTE_FORCED_ONLY=1` the router computes the
forced experts' dot products only. Each is the same serial loop as before, so
the weights are the same bits. `V4_ROUTE_FORCED_ONLY=2` also computes the full
set and compares the two bit for bit (`routeforced verify` lines, at every
mismatch and every 4,096 checks). Device logits (Vulkan) and precomputed logits
are unchanged; so is every score-routed layer.

Measured on the RTX 5080 server (3,278-token prompt, 36 tokens, `--memory-gb
16`, dev's merged switches, one binary, the arms alternated four times; the
text is the same in all eleven runs):

| | unset | `V4_ROUTE_FORCED_ONLY=1` |
|---|---|---|
| time to first token (s), median | 42.33 | 41.92 |
| prompt tokens per second, median | 77.44 | 78.21 |
| hash layers' routing per prompt (ms, `V4_MOE_BATCH_PROF=1`) | 802 | 33 |
| 35 tokens after the first (s), median | 9.60 | 9.58 |

Not all of the router's 0.77 s comes off the prompt: the expert bank's
prefetch of the next layer runs under it. The verify run checked every
hash-layer routing of one run: 0 mismatches. Not measured: Windows, HIP,
Vulkan, a CPU-only build (the CPU union routes through the same function). The
record is in `docs/experiments/v4-route-forced-only-2026-11-18/`.

## Prefill: segments, chunks, checkpoints

- **Chunks/segments.** Prefill runs layer-major over 128-token chunks
  (`V4_PREFILL_CHUNK`) inside 4096-token segments (`V4_PREFILL_SEGMENT`).
  Segments are atomic; the client-cancel poll runs between them and completed
  segments are recorded, so an identical retry resumes instead of restarting.
  Each segment re-sweeps every layer's routed experts through the transient
  bank, so fewer/larger segments = fewer disk sweeps, at the price of cancel
  latency (~2.5 min worst case at 4096). Progress lines `v4_prefill N/M tokens`
  print per segment on multi-segment prompts.
- **Prefix checkpoints** (`V4_PREFIX_CKPT`, min length `V4_PREFIX_CKPT_MIN`=512).
  The window/compressor/indexer state cannot rewind, so reuse across
  conversations needs a snapshot at the shared boundary. Three capture rules:
  (1) the gateway tells the engine where the rendered system turn ends
  (optional 8th `SUBMIT` header field) → snapshot there on the very first
  request; (2) fallback: the longest common prefix of two successive fresh
  prompts; (3) **prompt-end** snapshot after every prefill, because agent
  clients re-render the assistant reply, so strict "extends everything fed"
  reuse fails at the reply boundary. `V4_PREFIX_CKPT_SLOTS` (4) in-memory
  slots, LRU with prompt-end evicted first. Log lines: `v4_ckpt store
  prefix=N` / `prompt_end=N`, `v4_ckpt hit prefix=N`.
- **Persistence.** Prefix captures are written to `<model>/.coli_ckpt/`
  (`V4_PREFIX_CKPT_DISK`=1; `2` also persists prompt-end captures, `0` off;
  ~140 MB for an 8.3k-token prefix, config-fingerprinted, temp+rename) and
  loaded lazily on the first request after a restart — a fresh serve no
  longer re-prefills the system prompt.

### A prompt chunk's attention as one device chain (`V4_PREFILL_CHAIN`, opt-in)

With the CUDA tier, a prompt chunk's attention made the query on the card
(wq_b), brought it down for its bf16 round, per-head norm and RoPE on the host,
sent it up again for the cached sparse attention, brought the attended down for
its inverse RoPE and sent it up again for wo_a + wo_b. `V4_PREFILL_CHAIN=1`
runs that stretch as one chain on the card (`dsv4_cuda_attn_prefill_chain`):
the normalized query ranks go up once (with the chunk's kv rows, the RoPE
tables, the sinks and the selection, as one copy from a page-locked block) and
the outputs come down once. The query's projection takes the batched dense path
the host's call took, the norm and the RoPE are the decode chain's kernels over
the batch, the attention is the same cached kernel (plain or indexed), so the
outputs are the same bits. A chunk the chain declines makes its query on the
host and takes the usual paths.

`V4_PREFILL_CHAIN=2` runs the chain beside the host's path on every chunk and
layer and compares each output (`pfchain verify` lines); the host's outputs are
kept. `DSV4_PF_KPROF=1` prints the chain's stage times (`pfkprof`).
`make -C c dsv4-prefill-chain-test` (or the engine makefile's
`dsv4-cuda-tests`) compares the chain with the separate calls on the same
inputs, plain and indexed.

Measured on an RTX 5080 (Linux, Ryzen 9 3900X, `--memory-gb 16`, the 3,278-token
prompt, `V4_LAYER_FUSED=1` and the other merged decode switches): time to the
first token 43.9 → 35.1 s (medians of three alternated runs), the same text in
every run; the verify mode found no differing output over the prompt's 989
chunk-layers. The profiled attention stage drops from 31.4 to 17.1 s (the
query's stage 7.7 → 0.3 s, the RoPE 1.5 → 0.1 s, wo 2.3 → 0.2 s, the attention
itself, now the chain, 6.2 → 2.9 s), and part of the gain goes back to the
expert bank: with the attention faster, the next layer's bank upload is less
hidden behind it (the MoE's bank switch 2.0 → 7.1 s). At this budget the
prompt is now mostly bound by that upload.
The record is in `docs/experiments/v4-prefill-chain-2026-11-17/`, with the two
profiled runs (`DSV4_ATTN_PROF=1 V4_MOE_BATCH_PROF=1`, this change's parent and the
chain) beside the timed ones.

### A prompt chunk's compressor advances in one pass (`V4_COMP_BATCH`, opt-in)

The batched attention advanced its two ratio-4 compressors (the attention's and
the indexer's) token by token: per token the state rows, per fourth token the
pooling of eight rows and the emit's norm, RoPE and quantization, serially.
Every emit's rows are known before the chunk starts (the chunk's batched
projections and the rows carried in the state), so with `V4_COMP_BATCH=1` the
chunk's emits pool in one parallel pass over (emit, column), in the serial
emit's expression order per column, their tails run in parallel, and the state
rows are set as the walk leaves them; the indexer's keys are appended the same
way. A chunk that starts in the middle of a group of four (a prefix-checkpoint
resume, a `V4_PREFILL_CHUNK` that is not a multiple of 4) reads the open group's
carried rows where the walk left them. Ratio-128 layers keep the walk.
`V4_COMP_BATCH=2` runs the batch on a copy of the attention compressor and
compares every emit and the final state with the walk (`compbatch` lines).

Measured on the RTX 5080 box (`--memory-gb 16`, the 3,278-token prompt): with
`V4_PREFILL_CHAIN=1 V4_BANK_READ_LANES=2` the time to the first token goes
32.0 → 31.4 s, the same text; without them the prompt waits for its expert bank
and the gain disappears into that wait. The verify found no difference over
16,380 emits. The record is in `docs/experiments/v4-comp-batch-2026-11-17/`.

## Performance (RTX 5080 16 GB, 2× NVMe mirror, 32 GB RAM, i9-class CPU)

| scenario | before this tier | now |
|---|---|---|
| 826-token prefill (cold) | 578 s (CPU) | ~40 s |
| 3324-token prefill (cold) | 271 s (early GPU) | **90 s** (DeepGEMM), 225 s (generic DLL) |
| 8.3k opencode system prompt, first turn after start | ~600 s | **~4 min** — once per model (checkpoint on disk) |
| every later session with the same system prompt | 300 s | **6–9 s** |
| follow-up turn in a conversation (tool result) | 677 s | **6 s** |
| decode at 3.3k context | 0.6 tok/s | **1.5–1.6 tok/s** |

Where the time goes now: prefill ≈ 35 % expert-bank refill (disk-bound,
~6 GB/s across two NVMe), ≈ 35 % attention block (many small GPU stages +
host↔device syncs), ≈ 5 % MoE GEMM, rest indexer/dense/mHC. Decode ≈ 75 %
routed-expert reads (~230 × 12.6 MB per token from disk at 6 % VRAM hit
rate), rest GPU stages. More RAM/VRAM (higher expert hit rate) is the only
lever left below the disk limit; the optional layer placement below spreads
those caches across multiple GPUs.

Profilers: `DSV4_ATTN_PROF=1` (per chunk-layer `attnprof`/`blockprof`/
`idxprof`), `DSV4_DECODE_PROF=1` (per-token `decprof`), `DSV4_CUDA_MOE_PROF=1`,
`DSV4_IDX_VERIFY=1` (GPU indexer projection/scoring vs CPU, bitwise),
`V4_PREFIX_LOG=1` (checkpoint/hint decisions), `v4_mirror` per-drive I/O
telemetry after each request.

## GPU coverage

The generic kernels do not require Ampere. bf16 appears only as *storage* —
every use is `__bfloat162float` / `__float2bfloat16`, and the arithmetic is
fp32 — and fp8 weights are decoded through the 256-entry constant lookup
table the engine already carries, not fp8 tensor-core MMA. The generic
build's two activation-quantise kernels (`fp8_sim64`, `fp8_sim64_dynamic`)
do call `__nv_cvt_float_to_fp8`, but `cuda_fp8.h` resolves that to native
`cvt` PTX only at `__CUDA_ARCH__ >= 890` and to its own software path
below, so it builds and runs on older cards. All of it compiles unchanged
for sm_61, sm_70 and sm_75, so `CUDA_ARCH=portable-pre-ampere NO_TC=1`, built with
CUDA <= 12.9, extends the generic tier to Pascal, Volta and Turing. CUDA 13 dropped
`compute_61` (its `nvcc --list-gpu-arch` starts at `compute_75`), so nvcc
stops at once with `Unsupported gpu architecture 'compute_61'`. With CUDA 13,
a Turing card builds with `CUDA_ARCH=sm_75 NO_TC=1`.

`NO_TC=1` is required because the opt-in `DSV4_CUDA_TC` path calls cuBLASLt
block-scaling APIs (`CUBLASLT_MATMUL_DESC_A_SCALE_MODE` and friends) that need
CUDA >= 12.8 — a *toolkit* dependency, not an architecture one.

This preset stops at `sm_90` plus `compute_90` PTX rather than mirroring
`portable` up to `sm_120`. `compute_120` requires CUDA >= 12.8 — the same
toolkit floor `NO_TC=1` exists to stay below — so including it would make the
preset unbuildable by exactly the older toolkits its users tend to have. Newer
cards are still covered, through driver JIT of the `compute_90` PTX.

DeepGEMM is not available below sm_90 and cannot be made available: it calls
`cuTensorMapEncodeTiled` (TMA), a hardware unit introduced in Hopper, so there
is no software path to fall back to.

| build | GPUs | prefill | decode |
|---|---|---|---|
| CPU only (no DLL / `DSV4_CUDA=0` / Linux default) | — | CPU reference | CPU reference |
| generic DLL / `CUDA=1` | any sm_80+ | GPU attention block, indexer, generic batched MoE on the VRAM bank | GPU attention, indexer, expert mirrors |
| generic, pre-Ampere / `CUDA=1 CUDA_ARCH=portable-pre-ampere NO_TC=1`, CUDA <= 12.9 | sm_61 (Pascal), sm_70 (Volta), sm_75 (Turing) | as generic | as generic |
| DeepGEMM DLL / `CUDA=1 DEEPGEMM=1` | compute 12.x | as generic + tensor-core dense/MoE GEMMs | same as generic |
| multi-GPU layer placement | up to 16 visible CUDA devices | contiguous layer ranges, with dense mirrors and KV on the owning device | per-device expert caches; layers still execute sequentially |

The runtime check `dsv4_cuda_backend_arch_ok` admits sm_60 and up for the
generic build. It is deliberately independent of what the binary contains: a
`CUDA_ARCH=portable` build has no sm_61/sm_70/sm_75 cubin, and running it on such a
card fails at launch with `"no kernel image is available"` rather than producing
a wrong answer. Build with `portable-pre-ampere` for those cards.

### Multiple GPUs: layer placement

Set `DSV4_CUDA_DEVICES` to opt into contiguous layer placement:

```bash
DSV4_CUDA_DEVICES=0,1,2,3,4,5 COLI_CUDA_ATTN_BATCH=1 COLI_CUDA_MOE_BATCH=1 \
  python c/coli run --model /path/to/DeepSeek-V4-Flash-0731 --ram 48 --ngen 64 \
  "Explain why the sky is blue."
```

Build the CUDA engine first (`make -C c -f Makefile.deepseek-v4 deepseek-v4
CUDA=1 CUDA_ARCH=sm_120` for RTX 5090). Ordinals refer to the devices visible
through `CUDA_VISIBLE_DEVICES`, and list order determines layer order. For
43 layers and six cards, the ranges are 0–6, 7–13, 14–20, 21–27, 28–34 and
35–42. Startup prints each assignment. Invalid/duplicate lists and unavailable
multi-device configurations fail startup instead of silently running one card.
The single-device default is unchanged.

Each layer's dense tensors, attention KV and routed-expert mirrors live on its
assigned GPU. Cache limits and free-VRAM probes are per device. The transient
prefill bank moves at device boundaries; double-bank lookahead stays within a
device's layer range. MTP's separate expert cache stays on the first device.

This increases usable cache capacity, not parallel compute within a layer.
The engine still executes layers sequentially with CPU-canonical activations;
there is no six-way TP, EP, or overlapped pipeline. CPU expert-store reads can
still occur before a GPU cache hit, so RAM budget and disk traffic still matter.
Do not interpret aggregate VRAM occupancy as a throughput or numerical-parity
claim. Validate representative prompts against the single-device configuration.

Peer access is best-effort: if the driver cannot enable it for a pair, startup
logs the reason and continues, because contiguous layer placement does not
require P2P. A build with `COLI_DSV4_NCCL` initializes NCCL only for six devices
(the EP2 path); other counts do not need it. The exact head goes to the owning
(last) device with room, then any other device, then the CPU. A GGUF keeps its
dense matrices on device 0; `DSV4_CUDA_DEVICES` splits only the layer/expert
tier for a GGUF.

Each layer's KV ring and compressed-KV buffer are tied to their device; an
append from a different device is refused, so restart the engine after changing
the list.

Linux backend lifecycle check (requires at least two GPUs; exercises all listed
devices, duplicate-list refusal, active-context protection, and reopen with a
different KV owner). Run the whole CUDA unit set with:

```bash
make -C c -f Makefile.deepseek-v4 dsv4-cuda-tests CUDA=1 CUDA_ARCH=sm_120 DSV4_TEST_DEVICES=0,1
```

or one test directly:

```bash
make -C c -f Makefile.deepseek-v4 tests/test_dsv4_multigpu_cuda CUDA=1 CUDA_ARCH=sm_120
c/tests/test_dsv4_multigpu_cuda 0,1,2,3,4,5
```

## Vulkan (`VK=1`, any GPU with a Vulkan 1.2 driver)

`make deepseek-v4 VK=1` (the Vulkan headers and `glslc` at build time) links the shared
Vulkan backend and its routed-expert tier; `COLI_VULKAN=1` opens the device once
the engine has loaded. No usable device, or no shaders, and the run stays on the
CPU with one `[VK] deepseek_v4:` line that says so. Two things go to the device:

- **The matrices the engine keeps for its whole life**: the resident dense layers
  (fp8 128x128 blocks as fmt 12, fed the activation after the CPU's own E4M3
  rounding), the bf16 head, router and compressors (fmt 11). The `--oracle` path's
  per-forward copies, the indexer's `weights_proj` and the DSpark stages stay on
  the CPU.
- **The routed experts**, on the shared tier ([vulkan.md](vulkan.md#the-routed-expert-tier-vk_tierc)):
  a cache on the device that fills from the history and adapts while you chat,
  computed while the CPU computes the experts it does not hold. The experts go up
  as the store reads them, fp4 with a ue8m0 scale per 32 (MXFP4, fmt 7), with an
  activation of this engine's own that makes every rounding its CPU expert makes:
  x to E4M3 per 128 (on the host), gate and up to bf16, the weighted activation to
  bf16, down's input to E4M3 per 128, the output to bf16
  ([DeepSeek V4's activation](vulkan.md#deepseek-v4s-activation)). The decode step
  and the prefill union hand the device their routes first, the store lends the CPU
  only the experts the device did not take, and every position adds its experts in
  the CPU path's order, so on what was measured (Lavapipe, the tiny fixtures) the
  device's rows are the CPU's after those roundings: a served prompt's logprobs
  with every expert on the device come back byte for byte.

Where the dense matrices go follows the backend's one rule: on a device that shares
the CPU's RAM (an integrated GPU, Lavapipe) they stay on the CPU while the tier is
on, and `COLI_VK_DENSE=1` puts them on the device anyway. The tier's history is the
store's `.coli_usage`: its warm start reads the hottest experts straight from disk
outside the cache, and a routing the device served is counted as a lookup counts
one (pins, HITS and heat, the saved history). A hot expert the store keeps in its
rows16 layout is unpacked for the tier, and only when the tier will take it. EMAP
shows a device-resident expert as tier 2; each run and serve turn ends with a
`[VK] tier deepseek_v4` line (device and CPU shares, uploads, evictions, the time
the device hid). With the CUDA tier on, CUDA wins and the Vulkan tier stays off.
Variables: `COLI_VULKAN`, `COLI_VK_DENSE` and the `COLI_VK_TIER*` family in
[ENVIRONMENT.md](ENVIRONMENT.md#vulkan-any-gpu-with-a-vulkan-12-driver). CI runs it
on Lavapipe (`tests/vulkan_engines.sh deepseek`, `deepseek-sanitize`). The only GPU
it has run on is an Intel Iris Xe through Mesa's Dozen (Direct3D 12 under WSL),
for correctness: the same ids as the CPU in every configuration above. No speed
has been measured.

`COLI_VK_CHAIN=1` runs every layer as the dense chain instead
([vulkan.md](vulkan.md#deepseek-v4-on-the-chain)): the streams, the attention with its
window ring, compressors and indexer, every bf16 and E4M3 rounding the CPU makes, the
mHC sites and the shared expert on the device, one host round trip per layer for the
router and the routed experts; the host's state stays canonical. It needs resident
dense layers and declines under the CUDA tier. Off by default on an integrated GPU (not
measured on a V4 checkpoint); on the tiny fixtures every configuration gives the CPU's
tokens (`tests/vulkan_engines.sh deepseek-chain`, `deepseek-chain-sanitize`).

## Environment reference (V4 engine)

Defaults in parentheses; all read by `c/deepseek_v4.c` unless noted `.cu`.

**GPU tier**
| var | meaning |
|---|---|
| `DSV4_CUDA` (1) | master switch for the V4 GPU tier; `0` = CPU only |
| `DSV4_CUDA_DEVICE` (0) | single CUDA device ordinal, used when `DSV4_CUDA_DEVICES` is unset |
| `DSV4_CUDA_REQUIRE` (0) | `1` = the GPU tier must start: where it would fall back to the CPU (no backend DLL or a dependency of it, init failure, a device the build cannot run, `DSV4_CUDA=0`) the engine prints `v4_gpu error=gpu-required (<cause>)` and exits 1 instead of running the model on the CPU. A build without the tier refuses before reading any weight |
| `DSV4_CUDA_DEVICES` (unset) | ordered comma-separated distinct CUDA ordinals; split contiguous layers across these devices |
| `COLI_DSV4_DLL` | Windows: force a backend DLL, by file name or relative path (engine's folder) or absolute path (loader) |
| `COLI_CUDA_ATTN_BATCH` (0; 1 for a GGUF on the CUDA expert tier) | `1` = GPU batched prefill attention block + GPU decode attention/indexer; unset, it is on for a GGUF whose dense matrices the CUDA expert tier's device holds (`COLI_CUDA=1`, `COLI_CUDA_DENSE`), `0` keeps it on the CPU |
| `COLI_CUDA_MOE_BATCH` (0) | `1` = prefill MoE on the transient VRAM expert bank |
| `COLI_CUDA_MOE_BATCH_MIN` (256) | min fresh tokens to engage the bank |
| `DSV4_CUDA_EXPERT_MIRRORS` (4096) | per-device upper bound on decode VRAM expert mirrors (12.75 MiB each); each device's free VRAM sizes its cache at run time; minimum 8 (a smaller cache mirrors nothing) |
| `DSV4_CUDA_VRAM_RESERVE_MB` (600; with the bank 600 + the bank, ×2 with `COLI_CUDA_MOE_DOUBLE=1`, + 64 mirrors, logged as `v4_gpu mirror-reserve=`) | VRAM kept free on each device while **decode mirrors grow** (bank + attention buffers; the default only from 32 live mirrors on, see [VRAM budget](#vram-budget-and-per-card-settings)); an explicit value is used as given and, from 8 live mirrors on, kept free between free-VRAM probes. Mirror growth only — the resident preload and head use `DSV4_CUDA_RESIDENT_RESERVE_MB` |
| `DSV4_CUDA_RESIDENT_RESERVE_MB` (2800, min 256) | VRAM kept free while resident experts preload and the exact head uploads; separate from the mirror-growth reserve above |
| `DSV4_CUDA_RESIDENT_EXPERTS` (auto) | `auto` loads every routed expert when the budget fits and keeps the LRU cache on a budget refusal; `1` requires residency (a budget refusal or hard failure rejects engine open); `0` keeps the cache |
| `DSV4_CUDA_HEAD` (1) | exact vocabulary head on the GPU; `0` keeps it on the CPU |
| `DSV4_CUDA_HEAD_LAZY` (1) | upload the exact head at the first head call, after the prompt, instead of at engine open, where its 1 GiB (2 while packing) is taken before the dense mirrors and the prefill bank are sized; `0` uploads at open |
| `V4_HC_TEAM` (unset) | the OpenMP team of a decode token's hyper-connection steps: unset = the default team in a CPU run, and with the GPU tier on the mix on 6 threads and the column loops on the calling thread (the team sleeps through each layer's device work, and waking all of it four times a layer cost more than the loops); `0` = the default team everywhere, `N` = the mix on N threads. Same results whatever the team |
| `V4_LAYER_FUSED` (0) | `1` = a decode token's attention layer in one device round trip, and under it the chained forms and shared kernels listed below; `0` = the engine as before |
| `V4_LAYER_FUSED_VERIFY` (0), `DSV4_WO_VERIFY` (0) | `1` = run the fused layer (the chained tail) beside the usual path and count differing words per call (`lfverify`, `woverify`) |
| `V4_LAYER_FUSED_EMIT`, `V4_WO_CHAIN`, `V4_DECODE_PROJ6`, `V4_DECODE_GPU_PROJ`, `V4_IDX_FUSED` (follow `V4_LAYER_FUSED`) | the parts of the device attention, each switchable on its own: the emitting tokens through the fused layer, the chained tail, the projections in one trip, the device projections, the fused layer's indexer on the device |
| `DSV4_MV_WARP`, `DSV4_SATTN_V2`, `DSV4_IDX_COAL`, `DSV4_IDX_TILE` (follow `V4_LAYER_FUSED`) | backend kernels the existing entry points share with the device attention: a warp per row for the one-token matvecs, the cached sparse attention read once per selected row, the indexer's coalesced reads |
| `DSV4_LF_GRAPH` (1), `DSV4_CHAIN_PACK` (1), `DSV4_PROJ_ONEDL` (1), `DSV4_SATTN_SPLIT` (1), `DSV4_SATTN_SPLIT_DS` (128), `DSV4_SATTN_HPB` (4), `DSV4_SATTN_HPB_PF` (16), `DSV4_IDX_HEADW` (2), `DSV4_IDX_SCORE_K` (8), `DSV4_IDX_PROJ_WARP` (0), `DSV4_MV_WARP_UNROLL` (1), `DSV4_MV_WARP_LUT` (1), `DSV4_CS_POOL_FMA` (1), `V4_COMP_EMIT_PAR` | shapes of those kernels, each measured at its default; all give the same results |
| `DSV4_LF_KPROF`, `DSV4_LF_GPROF`, `DSV4_WO_KPROF`, `DSV4_PROJ_KPROF`, `DSV4_MV_WARP_VERIFY` (0) | per-kernel timers and checks of the device attention |
| `DSV4_CUDA_HEAD_DEVICE` (unset) | exact-head device: unset tries the owning (last) device with room, then any other; set an ordinal to try that device first |
| `DSV4_CUDA_HEAD_BATCH` (1) | batched exact head; `0` per-token |
| `DSV4_HEAD_VERIFY` (0) | `1` checks the batched head against the per-token path (diagnostic) |
| `DSV4_CUDA_RESIDENT_INDEXER` (1) | upload indexer query weights once per layer; `0` per call |
| `DSV4_CUDA_INDEXER_HEADS` (1) | indexer score heads on the device; `0` the block kernel |
| `DSV4_CUDA_INDEXER_PREP` (1) | indexer preparation on the device; `0` host path |
| `DSV4_CUDA_WO_DECODE` (1) | output projection's decode intermediates on the device; `0` host |
| `DSV4_CUDA_COMPRESSOR` (1) | compressor projection on the device; `0` host |
| `DSV4_CUDA_RESIDENT_ROUTE` (1) | device-side routing/MoE for a complete 256-expert table; `0` host routing |
| `DSV4_CUDA_BATCHED` (1) | batched BF16 routing path; `0` legacy |
| `DSV4_CUDA_HEAD` (1) | exact vocabulary head on the GPU; `0` keeps it on the CPU |
| `DSV4_CUDA_HEAD_BATCH` (1) | batched exact head; `0` per-token |
| `DSV4_HEAD_VERIFY` (0) | `1` checks the batched head against the per-token path (diagnostic) |
| `DSV4_CUDA_RESIDENT_INDEXER` (1) | upload indexer query weights once per layer; `0` per call |
| `DSV4_CUDA_INDEXER_HEADS` (1) | indexer score heads on the device; `0` the block kernel |
| `DSV4_CUDA_INDEXER_PREP` (1) | indexer preparation on the device; `0` host path |
| `DSV4_CUDA_WO_DECODE` (1) | output projection's decode intermediates on the device; `0` host |
| `V4_MTP_GPU_MIRRORS` (16) | separate mirror cache for the MTP drafter |
| `V4_MTP_GPU` (0) | `1` = with `V4_MTP=1` and the CUDA tier open, the MTP drafter's experts go through the tier's mirrors; off because the card's fp32 sums differ from the CPU's and a draft must match the target bit for bit. The launcher sets `0` |
| `V4_MTP_MISS` (96) | the expert records a draft may read from disk before the cache holds them (a cold first block routes to at most 90); lower it to warm gradually on a slow disk or a small cache. The launcher sets `96` |
| `V4_MTP_CONF` (0.55) | a drafted token is kept while its estimated survival (0.7 of the head's confidence, 0.3 of the observed acceptance at that position) clears this; `0` keeps the whole block. The launcher sets `0.55` |
| `V4_MTP_NOISE` (128799) | the token that fills a draft block after its anchor (out of the vocabulary: token 0) |
| `V4_MTP_LOG` (0) | `1` = a `[MTP] draft` line a round on stderr: its length, the five confidences, the miss budget left and each stage's time |
| `DSV4_CUDA_PIN_HOST` (1, `.cu`) | page-lock expert-cache slabs for DMA uploads |
| `DSV4_CUDA_MOE_GROUPED` (1, `.cu`) | expert-grouped MoE GEMM rows; `0` = legacy replicated |
| `V4_BANK_MAKE_ROOM` (0) | `1` = the decode mirror cache keeps only the 600 MiB headroom free and uses the prompt bank's VRAM; a bank, when a prompt creates it, releases the least recently used mirrors it needs (see [VRAM budget](#vram-budget-and-per-card-settings)); an explicit `DSV4_CUDA_VRAM_RESERVE_MB` still sets the reserve |
| `V4_MOE_BANK_FULL` (off) | `=N`: prefetch a whole layer's experts above N tokens (measured worse) |
| `V4_MOE_BANK_RESIDENT` (on) | a layer whose experts are all resident on the card (`DSV4_CUDA_RESIDENT_EXPERTS`) runs a prompt's MoE on the batched bank too, its slots copied on the card from the mirrors; `0`: the token pipeline |
| `DSV4_MOE_EXPERT_MAJOR` (1, `.cu`) | generic batched MoE: expert-major fp4 kernel (weights read once per chunk); `0` = one matvec per route; `_VERIFY=1` compares both bit for bit (keeps the per-route results, also with `0`) |
| `DSV4_MOE_EM_TB` (auto, `.cu`) | routes per pass of the expert-major kernel: unset = 2 below 4 routes per routed expert in the chunk, else 4; `2`, `3`, `4` or `6` forces one (anything else is ignored with a warning) |
| `DSV4_MM_WARP` (auto, `.cu`) | generic dense batch matmul, fp8 shapes whose I is a multiple of 256: warp-per-row kernel for I ≤ 1024 (unset, empty or `auto`), `1` = all of them, `0` = off; `DSV4_MM_WARP_VERIFY=1` compares bit for bit (keeps the old kernel's results, also with `0`) |
| `DSV4_CUDA_ACT_QUANT` (1, `.cu`) | the generic 128-block fp8 calls (`dsv4_cuda_matvec`, `_matvec_grouped`, `_wo_decode`, `_proj_batch`, the generic `_matmul_batch`) round their input to E4M3 per 128 on the device first, as `coli_fp8_matvec_ref` does on the CPU; `0` = the raw input (the behaviour before) |
| `V4_MOE_BATCH_PROF` (0) | `1` = one `moebprof` line per chunk-layer: switch (layer change: prefetch-worker wait, bank swap) / route / refill / compute ms |
| `V4_MIRROR_BLOCK` (0) | `1` = a decode mirror is one weight run and one scale run on the device, uploaded and recycled with two copies instead of six; experts whose host tensors are not two contiguous runs keep three tensors (see [A decode mirror as two runs](#a-decode-mirror-as-two-runs-v4_mirror_block-opt-in)) |
| `V4_MIRROR_BLOCK_VERIFY` (0) | `1` = read every two-run fill back and compare it with the host bytes (`verified= mismatches=` in the `v4_gpu mirror-block` exit line); slow |
| `V4_UPLOAD_THREAD` (0) | `1` = a decode step hands each mirror upload to an uploader thread and starts its lane's next read at once; the copies go on the device's second stream and the expert group is ordered after them by an event (see [The decode mirror uploads on an uploader thread](#the-decode-mirror-uploads-on-an-uploader-thread-v4_upload_thread-opt-in)) |
| `V4_UPLOAD_FENCE` (1) | with `V4_UPLOAD_THREAD=1`: `0` = the uploader drains the second stream after each mirror instead of the event |
| `V4_UPLOAD_PIECES` (0) | `N` = a decode lane's read lands in N pieces, each copied to a mirror reserved before the read as it lands (`1`: the whole record once it is in; 16 at most); needs `V4_UPLOAD_THREAD=1`, `V4_MIRROR_BLOCK=1` and `V4_SLAB_SHIFT` (see [A read copied to its mirror as it lands](#a-read-copied-to-its-mirror-as-it-lands-v4_upload_pieces-opt-in)) |
| `DSV4_UPLOAD_SUBMIT` (1, `.cu`) | `0` = an enqueued upload is not submitted to the driver at once (a stream status query after the copy); no difference measured on Windows |
| `V4_GPU_RESIDENT_FIRST` (0) | `1` = decode computes VRAM-mirrored experts without an expert-store lookup, and the RAM pins skip them (VRAM adds to the RAM tier); off under `DSV4_HYBRID=1` |
| `V4_HOT_SPLIT` (on for one HIP card below 10 GiB of `--vram`, else 0) | `1` = decode computes the experts mirrored in VRAM on the GPU while the CPU computes the others, and at most one expert per layer is uploaded, after it, by use count (see [Hot experts on the card, the rest on the CPU](#hot-experts-on-the-card-the-rest-on-the-cpu-v4_hot_split-on-below-10-gib-on-hip)); needs the shared experts in RAM |
| `DSV4_CUDA_PEER_DEVICE` (unset) | second GPU for a decode mirror pool (peer access required; unused under `DSV4_HYBRID=1`) |
| `DSV4_CUDA_PEER_COMPUTE` (1, `.cu`) | run the peer pool's experts on the peer GPU (both GPUs at the same SM version; `mode=` in the `peer-mirrors` line); `0` = read them in place over P2P; no effect with `DSV4_CUDA_BATCHED=0`, which reads them in place |
| `DSV4_CUDA_PEER_FAULT` (unset, `.cu`) | tests: `n` = the n-th peer-compute pass fails at its join with an error the devices survive, and the peer is latched off (that call recomputes on the primary); `n:lost` = the peer also counts as lost (the call fails, decode takes host copies); `n:sticky` = the error is a kernel fault's, which latches CUDA off for the whole process (every later call refused, host paths), as a real fault does |
| `DSV4_CUDA_PEER_MIRRORS` (4096) / `DSV4_CUDA_PEER_RESERVE_MB` (1024) | upper bound on peer pool mirrors (12.75 MiB each; free VRAM sizes the pool), minimum 8 (a smaller or non-numeric value leaves the pool off) / VRAM kept free on the peer |
| `DSV4_CUDA_PIN_CAP_GB` (20, `.cu`) | cap on page-locked expert-slab bytes for uploads, in GiB; negative = 0 (nothing pinned), empty or unparsable = 20, at most 1 PiB (no cap) |
| `V4_SERVE_STATS_LOG` (0) | `1` = per-turn `v4_serve_turn` (the turn's DONE/PROF numbers, VRAM-first totals) and `v4_dec_moe` (decode MoE totals) lines on stderr |

**Prefill / checkpoints**
| var | meaning |
|---|---|
| `V4_PREFILL_CHAIN` (0) | `1` = a prompt chunk's attention after the indexer as one device chain (see above); `2` = run the chain beside the host's path and compare every output (`pfchain verify`) |
| `DSV4_PF_KPROF` (0, `.cu`) | `1` = the prompt chain's stage times per call (`pfkprof`) |
| `V4_COMP_BATCH` (0) | `1` = a prompt chunk's compressor advances in one parallel pass (see above); `2` = verify against the per-token walk (`compbatch`) |
| `V4_PREFILL_CHUNK` (128) | chunk width, clamp [1,128] |
| `V4_PREFILL_SEGMENT` (4096) | atomic segment length (cancel/resume granularity, expert re-sweeps) |
| `V4_PREFIX_CKPT` (1) / `V4_PREFIX_CKPT_MIN` (512) / `V4_PREFIX_CKPT_SLOTS` (4) / `V4_PREFIX_CKPT_DISK` (1) | prefix checkpoints, see above |
| `V4_PREFIX_LOG` | log hint boundary / reuse decisions |
| `V4_IDX_BATCH` (1) | batched indexer selection in prefill; `0` = legacy per-token |
| `V4_IDX_IDENTITY` (0) | `1` = skip indexer scoring when every candidate fits under `index_topk` (index order instead of upstream's score order; ~8 % faster prefill, changes rounding) |
| `COLI_V4_ROWS16` (1) | `0` = never repack hot experts into the rows16 layout (reference matvec for all; numerics comparisons) |
| `CTX` (4096) / `NGEN` | context window / generation ceiling (CLI + serve) |

**Experts / I/O**
| var | meaning |
|---|---|
| `COLI_MODEL_MIRROR`, `SNAP_MIRROR`, `COLI_DISK_WEIGHTS` | dual-SSD read split (see ENVIRONMENT.md) |
| `V4_MOE_REFILL_GROUP` (6, max 16) | parallel lookups per bank refill group (bounded by pin slots; 12 measured best) |
| `V4_LOADER_LANES` (9, max 16) | persistent expert-loader threads for decode. The default suits the CPU path (1.41× decode, #1097); **with the GPU tier set `3`**: mirrors/RAM absorb most decode misses (9 lanes ≈ +4 % decode) while the extra readers contend with the MoE bank refill for the NVMe queues (~10 % slower prefill; measured on the reference box, v1.7.0) |
| `V4_EXPERT_UNION` (1) | per-chunk expert union batching on the CPU path |
| `COLI_V4_DIRECT` (1) | O_DIRECT streaming reads |
| `V4_RAM_PROMPT_COLD` (0) | `1` = while a prompt is read, the expert bank's reads go to the oldest end of the RAM cache's recency list, so the sweep over every expert keeps what RAM held and decode finds its experts (see [A prompt's expert reads at the cold end of the RAM cache](#a-prompts-expert-reads-at-the-cold-end-of-the-ram-cache-v4_ram_prompt_cold-opt-in)) |
| `V4_ROUTE_FORCED_ONLY` (0) | `1` = a hash layer's router computes only the forced experts' gate dot products (same bits); `2` = also the full set, compared (`routeforced verify` lines) (see [A hash layer's router computes only its experts' gate scores](#a-hash-layers-router-computes-only-its-experts-gate-scores-v4_route_forced_only-opt-in)) |
| `V4_SLAB_SHIFT` (1) | an expert record stays where its direct read landed and the views point there; `0` = moved to the slab's first byte after every read, as before (see [An expert record stays where its read landed](#an-expert-record-stays-where-its-read-landed-v4_slab_shift-on)) |
| `COLI_V4_AUTOPIN`, `COLI_V4_SAVE_USAGE` | hot-expert pinning from `.coli_usage` history |
| `COLI_V4_PREWARM` (unset) | the expert cache filled before the first request: unset, a serve (chat, web) reads every expert its RAM plan holds, or with a smaller cache each layer's most used ones in `.coli_usage`, before it says ready, in parallel with a progress line, and stops short of the RAM the plan keeps for the system; a one-shot run fills it as experts are used. `0` skips it, `1` fills it in every run (#2109) |

**Speculative decoding** (off by default): `V4_DRAFT`, `V4_MTP`, `V4_MTP_GB`,
`V4_MTP_MIN`, `V4_MTP_DRAFT`, `V4_MTP_PARTIAL_KEEP`, `V4_NGRAM` (1),
`V4_NGRAM_PARTIAL_KEEP`, `COLI_V4_MARKOV_SPEC`, `COLI_V4_MARKOV_BLOCK`,
`COLI_V4_MARKOV_KEEP`.

Why it is off: DSpark's markov drafter and full MTP are both implemented and
verified. A draft can save forward passes but never change a token, because
every accepted token is still the target's own argmax. Measured on real
multi-turn chat, they accepted 1 in 15 and 10 in 24, and the rejected-suffix
replay of this engine's recurrent attention state cost more than the drafts
saved: one 14-token answer took 495 seconds. So `V4_DRAFT` and `V4_MTP` default
to `0` and the code stays, with the numbers beside it, for whoever retries this
on faster storage.

**Diagnostics**: `DSV4_ATTN_PROF`, `DSV4_DECODE_PROF`, `DSV4_IDX_VERIFY`,
`DSV4_CUDA_MOE_PROF`, `DSV4_CUDA_DG_PROFILE`/`_AB`/`_DUMP` (`.cu`),
`COLI_NO_OMP_TUNE`, `OMP_NUM_THREADS`.

Note: `COLI_CUDA`, `COLI_GPU`, `CUDA_DENSE`, `COLI_CUDA_PIPE` in the serve
line are read by the CLI/`colibri.c` conventions; the V4 engine's own switch is
`DSV4_CUDA` and the two `COLI_CUDA_*_BATCH` gates above.

## Validation

Tiny fixture (generated locally, ignored):

```bash
python -m pip install -r tools/requirements-deepseek-v4-tiny.txt
make deepseek-v4-tiny-check
```

Real checkpoint oracle:

```bash
make deepseek-v4-oracle MODEL=/path/to/DeepSeek-V4-Flash \
  MEMORY_GB=32 ORACLE_TEACHER_FORCING=32 ORACLE_GREEDY=20
```

GPU tier evidence (2026-08): each stage was accepted with greedy text
byte-identical to the engine's own reference chain at the time (826- and
3324-token benchmark prompts, 8 tokens; strip the CLI's trailing
`TUNE decode:` line before comparing); the GPU indexer projection/scoring and
the CPU-replica fp8 matmul are checked bitwise by `DSV4_IDX_VERIFY=1`; the CUDA
numerics test is `c/tests/test_dsv4_sparse_attn_batch_cuda.c`. Different
kernels are not bit-identical to each other in general — a GPU run and a CPU
run of the same prompt diverge by a rounding flip after some tokens, exactly
as two CPU runs with different hot-expert sets do (next section) — so text
identity is a regression check within one configuration, not a proof across
configurations. The same holds across builds: a binary built with
`ARCH=native` and the release's (`x86-64-v3`) can differ by such a flip, the
compiler having chosen other instructions (FMA contraction, vector width) for
the same arithmetic (#1906 saw one word change after 384 characters), so a
check of exact text compares runs of one binary.

### Linux CUDA tier under WSL2 (2026-08-16)

Ubuntu 22.04 on WSL2 (15 GB guest RAM, model read over `/mnt/c` + `/mnt/d`,
`--memory-gb 11`, canonical GPU env), prompt "Say hello in exactly one short
sentence.", 12-token ceiling. Both Linux binaries produced `Hello!` + EOS,
the same as the Windows engine on the same prompt; the wall-clock gap is the
9p file system (expert streaming), not the tier:

| build | tier | ttft | 3 decode tokens |
|---|---|---|---|
| Linux `CUDA=1 DEEPGEMM=1` (sm_120a) | `[DSV4 CUDA] device 0 ... sm_120`, dense mirrors 6.27 GiB | 119.9 s | 32.4 s |
| Linux `CUDA=1 CUDA_ARCH=portable` (generic) | same | 122.1 s | 33.2 s |
| Windows `deepseek_v4.exe` + `coli_cuda_dsv4_dg.dll` (NTFS, 2× NVMe) | same | 16.8 s | 2.0 s |

A native Linux box with the checkpoint on local NVMe is still the missing
measurement (host-slab pinning is Windows-only, so refill is pageable there).

### CPU-only audit (2026-08-15/16)

Question: does the CPU path still compute what upstream `dev` computes after
the GPU work? Method: 826-token prompt, 48 greedy tokens, real checkpoint,
upstream `dev` engine built from its own tree vs this tree's engine built
without the GPU tier (the Linux/macOS build shape) and with the tier
disabled.

- Compiles clean without `COLI_V4_GPU_TIER`; the tiny torch-reference suite
  (`tests/test_deepseek_v4_tiny.py`) is token-exact on the CPU-only build for
  every target case.
- On the real checkpoint, greedy text is **not** a stable identity check
  across configurations, in upstream itself: hot (cache-resident) experts run
  the vectorized `rows16` kernel while cold ones run the reference matvec, the
  two accumulate in different orders, and which experts are hot depends on the
  autopin history (`.coli_usage`, rewritten by every run), the chunk width and
  the hit pattern. Upstream produced different 48-token texts with and without
  its history; so did this tree; every variant is a coherent answer differing
  by a rounding flip a few tokens in.
- With that variable removed on both sides (`COLI_V4_ROWS16=0`
  `COLI_V4_AUTOPIN=0 COLI_V4_SAVE_USAGE=0`: reference kernels only, no
  history) **upstream and this tree's CPU-only build produce identical
  48-token text** — the CPU math is unchanged.
- One change of this branch did alter CPU accumulation order and is now off
  by default: the indexer identity short-circuit for `count <= index_topk`
  (returned candidates in index order; upstream returns them in score order,
  and the sparse attention reference sums in that order). `V4_IDX_IDENTITY=1`
  re-enables it (~8 % faster prefill on GPU, e.g. 96 s -> 88 s at 3.3k).
- CPU-only prefill speed: chunk 128 vs 64 identical within noise (788 vs
  797 s for 826 tokens); the pinned-slab, pipelined refill and all kernel
  work are GPU-only and do not touch the CPU path.
- Degenerate config guarded: a decode expert mirror cache below 8 entries
  (`DSV4_CUDA_EXPERT_MIRRORS<8`) recycled a slot still referenced within one
  layer and produced garbage; such caches now stay on the CPU.

## Follow-ups

- Non-greedy sampling and more serving slots.
- Linux CUDA tier: measure on a native Linux box (WSL2 verified), POSIX host pinning.
- Tensor/expert parallel execution within a layer (not provided by layer placement).
- Shared replacements for the two temporary private quant paths (rows16 cache).

### Resident decode experts

The CUDA decode pipeline checks the owning device's expert cache before starting
host expert loaders. If every routed expert and the shared expert are mirrored,
it runs the fused MoE directly from those device weights. The cache mutex stays
held until the synchronous backend returns, preventing refill/eviction of the
selected buffers. Partial or incomplete residency and declined fusion use the
existing loader/group fallback. Shared expert bindings use w1 (gate), w3 (up),
and w2 (down).

This adapts Naruto's resident expert-table execution approach
(`core/model/deepseek_v4_moe.cc`, `DeviceRoutedExpertsInvocation`, revision
6634772) to Colibri's existing CUDA mirrors. It does not import Naruto's TP2,
EP2, SM121 kernels, or graph runtime. Cold loads and partial-hit tokens still
use host expert storage; this is not full model preloading.

Validation covers six-device cache ownership, full/partial/incomplete residency,
locking through compute, backend-decline fallback, and CPU compilation. The subsequent
[six-RTX-5090 test](experiments/dsv4-resident-2026-09-27.md) measured about 3.8%
median decode improvement against an otherwise identical fused-path control.
Its output matches that control, but differs from the original unfused baseline;
this is not a claim of numerical equivalence or general model-quality validation.

### Full routed-expert residency (automatic)

With the CUDA build, the engine automatically loads every target routed expert
onto its layer's owning device when the resident runtime tier and per-device
VRAM budgets allow it. `DSV4_CUDA_RESIDENT_EXPERTS=auto` is the default; `0`
keeps the LRU cache, and `1` requires full residency or rejects engine open.
Insufficient VRAM or an unsupported tier in automatic mode retains the cache
path and logs the reason. Other loading failures still reject engine open. The immutable table is indexed directly by layer
and expert, following Naruto's prebuilt device expert-table approach. Target
experts are never evicted; MTP experts retain their separate cache.

The loader uploads dense mirrors first, checks every device's available VRAM
against its complete expert footprint plus `DSV4_CUDA_RESIDENT_RESERVE_MB`
(default 2800 MiB, minimum 256 MiB), then uploads experts. That reserve is
separate from `DSV4_CUDA_VRAM_RESERVE_MB`, which sizes the decode mirror cache's
bank-aware growth guard. The resident reserve overrides the LRU mirror capacity:
the table has exactly one slot per assigned expert. A failed host lookup,
unsupported tensor layout or upload aborts engine open and releases partial
allocations; in `auto` those hard failures still reject the engine, while a
budget refusal keeps the cache. Publication occurs only when all cards have
completed loading. A resident execution failure is reported rather than
silently loading experts on the CPU.

Prefill currently uses the per-token GPU MoE pipeline with these same tables,
not the CPU expert union or a duplicate streaming expert bank. This removes
expert host reads after preload but does not implement batched resident MoE,
TP/EP, device-only activations, or SM120 MMA kernels. Startup reads the complete
expert set; cold-start latency and steady-state decode must be measured
separately. Host expert-cache memory is still governed by the existing budget.

On six RTX 5090 GPUs, a short 64-token test measured 6.155 token/s median
(three runs) versus 2.149 with the option off (one run), with identical output.
Preloading took about 73 seconds and increased total cold-process latency.
See the [full report and raw results](experiments/dsv4-full-resident-2026-09-27.md)
for the scope, startup cost, and remaining validation limits.

On 24 GB cards the complete table can exceed the budget. Measured at the
2026-11-03 head on two RTX 3090s (500/450 W), both the full 256-expert model and
the 150B REAP checkpoint logged `resident-experts=cache-fallback` at
`free≈16.6 GiB reserve=2800 MiB`; the gains there are kernel-side. REAP decoded
1.22x one GPU and 1.54x two GPUs against dev one GPU; the full model 1.19x and
~1.36x; long-prompt TTFT 0.89x. The exact head (`DSV4_CUDA_HEAD`) goes to the
owning (last) device with room, then any other device, then the CPU.

### Device-resident routing (default with full residency)

For the supported 256-expert/top-6 profile, the resident table also owns a small
borrowed-weight CUDA descriptor table per layer. Routing, ascending expert-ID
ordering, descriptor selection and MoE now execute on one device stream: there
is one activation upload and one result download, without copying top-k results
back to the host. The existing BF16 rounding and expert accumulation order are
preserved; no extra input quantization is introduced.

`DSV4_CUDA_RESIDENT_ROUTE=0` selects the previous host-routed path. The default
uses device routing when the complete table exists. An older Windows DLL can
decline the optional new entry point and retain the original path. Explicit
`DSV4_CUDA_BATCHED=0` and builds disabling BF16 routing retain their original
execution paths. Attention, mHC, layer boundaries and the output head are not
made device-only by this change.

The [device-routing validation](experiments/dsv4-device-route-2026-09-27.md)
covers exact kernel parity, six-device default selection, single-device budget
fallback, and the remaining Attention bottleneck. Measured short-request decode
remains around 6.1–6.2 token/s; the route-only comparison is too small to claim a
stable throughput gain.

### Native quantization and resident indexer projections

The generic CUDA path uses native E4M3 conversion instead of searching 255
codes per activation, and bit decoding for E2M1. Ties-to-even, positive zero
from the old encoder, and the existing activation scaling remain unchanged.
SM89+ uses hardware E4M3 decoding; older targets use the equivalent bit layout.
Resident routing uses the existing warp Top-6 kernel, retaining the original
expert-ID tie break and sequential normalization of the six selected weights.

With batched CUDA attention enabled, indexer query weights now upload once
during layer loading. These mirrors preserve the original rows8/row-major
layout, float scales, and exact reference reduction order; they are not generic
FP8 GEMM mirrors. They count toward dense residency before full expert budget
checks and are released with their owning layer on the assigned device.
`DSV4_CUDA_RESIDENT_INDEXER=0` retains per-call weight uploads. Missing optional
DLL exports or unavailable mirrors retain that original fallback.

These changes are default behavior for the applicable CUDA paths. They do not
enable speculation, tensor parallelism, or a device-only Attention pipeline.
See the [Naruto comparison and measurements](experiments/dsv4-naruto-gap-2026-09-28.md).
