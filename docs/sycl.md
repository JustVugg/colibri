# SYCL backend (Linux, Intel GPUs)

colibrì includes an opt-in SYCL backend for Intel GPUs. It is the same backend the CUDA build has, written
for oneAPI's compiler: one source tree serves the Data Center GPU Max (Ponte Vecchio) and the Arc B-series
and Arc Pro B-series cards (Battlemage, Xe2), and it exports the same `coli_cuda_*` entry points, so the
engines' card paths run on an Intel card without being edited. What the CUDA documentation says about the
tier, the chain and the placement therefore holds here too; this page says what differs, what was measured on
Intel cards, and what is not there. The counterpart pages are [cuda.md](cuda.md) and
[qwen36-cuda-tier.md](qwen36-cuda-tier.md) (the Intel counterpart of the second is [qwen36-sycl-tier.md](qwen36-sycl-tier.md)).

On a SYCL build the card is switched on with `COLI_SYCL=1`, and every switch that carries the name `COLI_CUDA_<x>`
on a CUDA build is read as `COLI_SYCL_<x>` (and `CUDA_<x>`, such as `CUDA_EXPERT_GB`, as `SYCL_<x>`) (`COLI_SYCL_CHAIN`, `COLI_SYCL_CHAIN_SPLIT`, `COLI_SYCL_EXPERT_ARENA`,
and so on). Switches that exist only on Intel cards are `COLI_SYCL_*`. The old `COLI_CUDA*` names are accepted
as aliases on a SYCL build; when both are set, the old name's value wins and one line says so
([ENVIRONMENT.md](ENVIRONMENT.md#names-on-a-sycl-build)). Log lines of the backend start with `[SYCL]`, and
the device is called a card.

```bash
cd c
make qwen36 SYCL=1 SYCL_DEVICES=bmg            # an Arc B-series or Arc Pro card; pvc for a Data Center GPU Max
COLI_SYCL=1 COLI_GPUS=0 SNAP=/path/to/qwen36-35b-int4 ./qwen36 256 4 prompt.txt
```

Requirements: Linux, the card's kernel driver (`xe` for the Arc B-series; `xe` or `i915` for a Data Center
GPU Max), Intel's compute runtime with Level Zero and `ocloc`, and oneAPI's DPC++/C++ compiler. The oneAPI
2026.2 toolchain and the compute runtime 26.35 were used for the B60 measurements below, oneAPI 2025.3 for
the Max measurements. `coli setup --backend sycl` checks all of it, offers to install what is missing and
builds the engine ([quickstart.md](quickstart.md#intel-gpus-the-sycl-backend),
[AI_SETUP.md](AI_SETUP.md#how-the-engine-build-is-chosen)); this page does not repeat that flow. Requesting
the card with a CPU-only binary, an invalid card number or a runtime that sees no card fails at startup
instead of falling back silently.

## Which cards

| Family | Cards | `SYCL_DEVICES` | Sub-group width by default | Matrix engines (XMX) |
|---|---|---|---|---|
| Battlemage (Xe2) | Arc Pro B60 and B70, Arc B580 and B570 | `bmg` | 16 | on, from the shapes the card lists |
| Ponte Vecchio | Data Center GPU Max 1100 and 1550 | `pvc` | 32 | on, from the shapes the card lists |
| Xe2 / Xe3 integrated | Lunar Lake, Panther Lake, Wildcat Lake | `lnl`, `ptl` (Wildcat Lake: SPIR-V, compiled by the driver) | 16 | from the query |
| Earlier Xe and gen | Arrow Lake, Meteor Lake, Alchemist, Xe-LP, gen 8 to 11 | none: SPIR-V, compiled by the driver | 16 | off, or from the query |

Only two families were measured: the Arc Pro B60 (Battlemage, 24 GB, December 2026) and the Data Center
GPU Max 1100 (48 GB, November 2026). Every other row is the profile's decision from the values the card
reports, not a measurement. Nothing about the card is decided at compile time: the backend reads the architecture,
the sub-group widths, the number of execution units, the local memory and the matrix shapes when it opens the
card, and the kernels that were written at sub-group 32 exist at 16 and 32 as well. A card of a family the
code has never heard of gets the generic profile from the queried values and runs. The rules and the PCI ids
are in [c/sycl/README.md](../c/sycl/README.md#detection).

The machine of the B60 measurements: four Arc Pro B60 cards (Battlemage, 24 GB each), two of them behind a
PCIe 5.0 x8 link and two behind PCIe 4.0 x8, one Xeon Platinum 8580 (60 cores, two memory nodes), oneAPI 2026.2.
The Max machine of November: a Xeon w9-3595X (60 cores, one memory node), 503 GB of RAM, 48 GB Max 1100
cards (i915 DKMS 1.25, Level Zero), oneAPI 2025.3.

## Building

The compiler is oneAPI's `icpx` (DPC++), used only for the SYCL units; the C engine stays on gcc. Each SYCL unit
compiles to a fat object (host code and device IR), and one `-fsycl-link` step compiles every kernel ahead of
time for the cards in `SYCL_DEVICES` and writes the plain object that holds the device images and their
registration, so the engines' ordinary gcc link line takes the SYCL objects like any other.

```bash
source /opt/intel/oneapi/setvars.sh
cd c
make qwen36 qwen38 colibri SYCL=1 SYCL_DEVICES=bmg ARCH=sapphirerapids
```

| Variable | Default | Meaning |
|---|---|---|
| `SYCL` | `0` | `1` builds the engines against the SYCL backend. Refuses `CUDA=1` and `HIP=1` (each builds the one backend ABI); `VK=1` stays independent. Linux only |
| `SYCL_DEVICES` | `pvc,bmg` | ocloc's `-device` list: the cards that carry native code in the binary. Any other Intel GPU still runs, because the binary also carries SPIR-V and the driver compiles it at first use. `SYCL_DEVICES=bmg` for the Arc cards, `pvc` for the Max, `pvc,bmg,lnl,ptl` for more; the default carries `pvc` and `bmg` in one binary |
| `SYCL_TARGETS` | `spir64_gen` | `spir64` builds SPIR-V only (no ocloc, every card compiles at first use): a faster build for a check |
| `SYCL_IEEE_DIV_SQRT` | `0` | `1` asks IGC for correctly rounded fp32 division and square root; needs `spir64_gen`. Experimental; the default is the qualified OpenCL precision |
| `ICPX`, `ICPXFLAGS` | `icpx`, see the Makefile | the compiler and its flags. `-fp-model=precise` matters: icpx defaults to fast math, which the backend's fmt=8 guard refuses by design |
| `ARCH` | `native` | the C engine's `-march`. Use `sapphirerapids` on a Xeon with AMX (`x86-64-v4` has no AMX); `x86-64-v3` for a host without AVX-512 |

Build times: `make qwen36 SYCL=1 SYCL_DEVICES=bmg ARCH=sapphirerapids` took 6 min 34 s on the bare-metal B60 machine
(`20261218`); on the first day's virtual machine the same build took about 3 min and the `ARCH=x86-64-v4` build with one test 2 min 47 s;
`qwen36` and `qwen38` together took 7 min 18 s on the rebased branch. The CPU build of `qwen36` takes about 28 s. With kernels compiled ahead of time
the first run on a card has no compile delay (first token 0.146 s on the first run after a build; 25.8 s on an
earlier machine that had no `ocloc`).

A build that carries no GPU code needs no card: `make sycl-compile SYCL=1` compiles every SYCL object and the device link
(CI without a GPU), `make sycl-profile-test` runs the host-only test of the profile's decisions anywhere.
The other test targets, the files and the Docker image are described in
[c/sycl/README.md](../c/sycl/README.md) (building from source, the image `Dockerfile.sycl` and its runtime
image).

**The image.** `c/sycl/Dockerfile.sycl` builds the engines in oneAPI's basekit image and copies them, the launcher and the tests into oneAPI's runtime image, so no icpx is needed on the host:

```bash
docker build -t colibri-sycl -f c/sycl/Dockerfile.sycl .
docker run --rm --device /dev/dri --group-add $(getent group render | cut -d: -f3) \
    -v /path/to/qwen36-35b-int4:/model colibri-sycl info
```

The container's user is not root: `--device /dev/dri` gives it the card nodes and `--group-add` the host's render group. For one card, pass that card's two nodes
(`--device /dev/dri/cardN --device /dev/dri/renderDM`; `ls -l /dev/dri/by-path` maps them). The runtime image carries `libsycl` and the Level Zero adapter
(compute runtime 25.18, the stack of the host the image was written on), so the binaries run in the container, not necessarily on a host with another runtime; the image copies `libumf.so.1`
and `libhwloc.so.15` from the basekit stage, because without them no adapter loads and the engine reports no card (`COLI_SYCL_LIST=1` prints `0 GPU devices`).

`coli setup --backend sycl --gpu N` does the whole thing for a user: finds the card on the PCI list,
checks the toolchain, offers the installation with a y/N question, builds the engine, saves the library folders
so that `setvars.sh` is not needed to run it, and ends with three Level Zero checks (the card listed, a kernel
bit-checked against the host by `test_sycl_hello`, the engine's first forward). `coli doctor --gpu N` runs the
same checks later. On an Arc Pro B60 the setup with a model already on disk took 29 s and ended with three
`[SYCL] pass:` lines ("The Intel card is working as expected").

## Optional oneDNN attention

The optional graph handles local causal prompt attention with FP16 keys and
values on an in-order queue. Decode, selected rows, windows, attention sinks
and ring caches keep the existing kernels. An initial chunk below 2,048 rows
also stays on the existing path. Later chunks with a cached prefix can use
oneDNN from 16 rows at the default flash threshold.

The tested oneDNN revision is `8b092fef54c694593f31626d756cd8f3340966c8`
(3.15.0). It includes the short-row store fix. Use a source checkout with
that Git revision visible to CMake. Build the CPU and Intel GPU runtimes
with SYCL, use TBB for CPU threading and check that the engine loads only
one OpenMP runtime. In a oneAPI shell with `DNNLROOT` pointing to this
installation and the current directory set to `c`, run

```bash
export LD_LIBRARY_PATH="$DNNLROOT/lib:${LD_LIBRARY_PATH:-}"
make qwen36 SYCL=1 SYCL_DEVICES=bmg SYCL_DNNL=1 ARCH=sapphirerapids
ldd ./qwen36
export COLI_SYCL_DNNL_ATTN=1 Q36_KV=f16
```

Select the card explicitly as described below. The enabled binary needs
the shared library at startup. A different reported revision, oneDNN
execution profiling or an unrecognized verbose setting disables the path.
Use `COLI_SYCL_DNNL_ATTN=0` for a runtime comparison. Build with
`SYCL_DNNL=0` to remove the dependency. See the [queue and memory
limits](../c/sycl/README.md#optional-onednn-attention).

For direct Qwen3.6-35B-A3B text inference, `Q36_YARN=4` with an explicit
`Q36_MAXT` permits up to 1,010,000 total positions. Requests through
262,144 positions use native frequencies. Longer requests use static 4×
scaling from the first position. This experiment excludes serving and
multimodal inputs. See [memory planning](qwen36-sycl-tier.md#host-tested-memory-planning-for-native-int4)
before increasing the limit. By default, the 40-layer trunk and FP16 KV mirror need
space on the first card. The expert tier can use system RAM. For direct
text requests the experimental `COLI_SYCL_KV_DEVICES` and
`COLI_SYCL_KV_HOST_LAYERS` options can place whole layers of the mirror
on peers or in host memory. See [the environment reference](ENVIRONMENT.md).

### Known limits on Arc Pro B60

The Qwen3.6 SYCL path is experimental. It requires a SYCL build and an
explicit request for the GPU. Two incidents remain unresolved.

* With 262,144 positions reserved for an 8,448-token prompt, a B60 lost
  its device after a copy-engine timeout and the kernel reset the tile.
  Later runs with smaller expert allocations completed. This does not
  establish a safe maximum or identify the cause. Size the cache for the
  actual request and leave space on each card for scratch and transfers.
* In a separate run, the kernel reported an RCU stall in the Xe driver
  while a monitor read per-process DRM file-descriptor statistics during
  teardown. Avoid polling GPU `fdinfo` during these runs.

Stop testing on a device loss or kernel stall and check the kernel log
before further use. To avoid this experimental path, use the CPU build.
Disabling oneDNN alone leaves the SYCL backend active.

## Choosing the card

- `COLI_SYCL=1` switches the card path on for an engine (the counterpart of `COLI_CUDA=1`). `COLI_GPU` and `COLI_GPUS` (`COLI_GPUS=0,1`)
  name the cards; `coli ... --gpu 0,1` sets it, `--gpu none` turns the card off.
- A card number is a position in the list the backend enumerates: Level Zero's GPUs in PCI order. The OpenCL
  view of the same cards is not listed twice. On the B60 machine the numbers 0 and 1 are the cards on the PCIe 5.0
  link and 2 and 3 the cards on the PCIe 4.0 link.
- `coli-sycl-list` (and `coli-sycl-list --json`) prints the cards in that order with name, PCI address and id and
  the total and free bytes, without opening a device and without a model; every SYCL build makes it beside the
  engines. It is what the launcher's planner reads (the way it reads `nvidia-smi`), so `coli plan`, `coli tune` and
  `coli bench` see Intel cards. `COLI_SYCL_LIST=1` in front of an engine prints the profile of every card (architecture,
  sub-groups, execution units, local memory, matrix shapes, platform, driver) and exits; it is the first thing to
  run on a new machine. The planner needs the oneAPI environment to load the lister: without it the plan says
  so, with the loader's own line, instead of planning the CPU silently.
- On a card the engine names its profile when it opens it: `[SYCL] device N: <name>, <GB>, profile <name>, <EUs>, SLM,
  xmx on|off`. The four B60s on the machine above each report 25,669,140,480 bytes, 24,341,319,680 of them free.
- Name the card in every command on a machine with several cards, and check that no other run uses it.

## The VRAM expert tier on Intel cards

The tier, its heat-ordered placement, the warm start and the promotions are the CUDA tier's
([cuda.md](cuda.md#the-vram-expert-tier), [qwen36-sycl-tier.md](qwen36-sycl-tier.md)). What differs on Intel:

- **The arena** (`COLI_SYCL_EXPERT_ARENA`): the native int4 experts of qwen36 sit in one device arena a card, staged
  through page-locked buffers. The measured defaults turn it on where the card is a Max (the Qwen3.6 load: expert warm
  start 9.5 to 11.5 s down to 1.25 s on a restart, 4.0 s on the first start after the page cache is empty;
  Max 1100, November) and on an Arc Pro B60 when the host's full expert tier is active.
- **One model, one card.** For Qwen3.6-35B-A3B int4 all 10,240 experts (16.9 GB) and the trunk fit one 24 GB B60 inside a 20.4 GB
  allowance at the launcher's 65,536-token context: 19.0 GiB of card memory were in use during a decode run
  and the card's compute engine was 97 to 100% busy from the end of the expert upload to the end. A second card
  adds bandwidth, not room.
- **Loading:** 4.5 s for the resident weights and 11.2 to 11.5 s to put the experts on the card in the first
  runs (`20261218-gpu0-gen-r1`); 3 s with the experts loaded in parallel on the rebased branch.
- A start beside a busy card used to fall back to the CPU, with another text, in 4 of 8 pairs of starts (Max): the measured
  defaults turn the start-up race against the CPU off (`COLI_TRUNK_PROBE=0`) on a Max, and a pipelined probe is on
  in a SYCL build (`COLI_TRUNK_PROBE_PIPE`).

### Grouped Qwen3.6 experts

For a Qwen3.6 planar INT4 model with all experts cached in RAM, try
`Q36_SYCL_ROUTE=auto Q36_EXPERT_AMX=1`. Both switches default to off.
The default dispatcher is also available with `Q36_SYCL_ROUTE=legacy`.

On eligible prompt chunks of 32 to 4,096 rows, the chain collects routed rows by
expert. Fully resident layers that already run inside the device frame keep that path.
For layers handled by the dispatcher, three explicit settings can be compared.

| Q36_SYCL_ROUTE | Placement |
| --- | --- |
| `cpu` | Run the selected experts together on the CPU. |
| `hybrid` | Run groups on their GPUs and compute missing experts on the CPU. With a full RAM cache the CPU worker can overlap the GPU groups. |
| `gpu` | Run resident groups on the GPUs. Try to upload each selected missing expert once for its rows. |

`auto` times two samples of each viable placement on different layers, grouped
by prompt size and miss fraction. The measured time includes transfers and
reduction. A change of placement requires a 5% advantage. With no misses,
the resident GPUs handle the work. On a short input there may be too few
layers to finish sampling.

For `auto` and `gpu`, each partially filled native gs64 arena with room
reserves one slot for temporary uploads. This can cost one resident expert
per affected card. The slot is separate from the `QT_ADAPTIVE=1` prefetch
spare. A declined group falls back to the CPU. A failed submitted operation
aborts the pass. There is no new pinned host expert pool.

`Q36_EXPERT_AMX=1` enables grouped CPU INT4 computation with 32-element
activation scales on compatible Linux x86-64 builds. AMX INT8 support, tile
permission and a large enough group are required. The vector path handles
small groups and single-token decode. Use `AMX=0` to disable tiles.

For single-card, single-token decode with stable planar weights, the four
opt-in modes replace a pair of queue signals and runner polling with one
ordered host task per partial layer. On a mixed layer the device checks
the selected IDs against the current expert table. It returns IDs for the
heat counters. Only a miss returns weights and the activation row and calls
the CPU evaluator. On a hit the device clears the previous host contribution
and the host task only checks the flag and counts the skip. The queue still
waits for that task. A fully resident layer needs no host task. Set
`Q36_SYCL_ROUTE_GUARD=0` to restore unconditional readback and evaluation.
Other layouts keep their existing dispatch path.

The `device route guard` line counts skipped evaluator calls. The `route sync`
line includes those skips in both ordered checks and ordered hits. The
`route batches` line reports prompt placements, actual staged and fallback
rows, and CPU AMX batches. A zero polling time does not measure total queue
latency.

### Qwen3.6 decode promotions

With the native SYCL INT4 arena, a hot expert in RAM can replace a colder
expert in VRAM. A promotion cannot take a slot from a fully resident layer.
If no suitable slot remains, the expert stays in RAM. Shrinking the arena
to make room for the KV cache can still evict experts. The layer stays
on its assigned device.

`QT_ADAPTIVE=1` groups initial placement by layer. On one GPU with pinned
staging, set `Q36_SYCL_GROUP_PROMOTE=1 COLI_SYCL_CHAIN_PROMOTE=4` to allow
up to four decode promotions per step from eligible partial layers. This
uses the existing upload slots and suspends background prefetch while the
chain holds the tier. Leave `Q36_SYCL_GROUP_PROMOTE` unset to keep the
previous adaptive policy. The single-card switch does not enable cross-card
migration.

Uploads combine adjacent matrices and scales only when both the staging
range and the destination range are contiguous within their respective
allocations. The `promotion uploads` line compares the original piece
count with submitted copies. On supported x86 hosts the signed INT4
converter uses AVX-512F and AVX-512BW for two 32-byte blocks at a time,
AVX2 for a remaining block, and a scalar fallback on older hosts.
Conversion changes the byte layout without requantizing the weights.

From `c/`, build and run `tests/test_qwen36_int4_signed`,
`tests/test_qwen36_expert_upload` and `tests/test_qwen36_tier_adaptive`
for the host checks. With a SYCL build, run
`sycl/tests/test_sycl_route_guard --device N` on an idle selected GPU.
It checks both readback and reuse of the host buffers after a miss.

## The device chain and the Battlemage profile

`COLI_SYCL_CHAIN` (on by default for qwen36) runs every layer as one chain on the card
(`cuda_chain.h`, `qwen36_cuda_chain.h`; the SYCL table is `c/sycl/chain_sycl.cpp`). On a decode step Qwen3.6 sends about
800 operations a token, in one frame. The SYCL table implements the chain's ops, with the hybrid steps' flags as
host tasks on the chain's queue (never a kernel that touches host memory with an atomic), and leaves the
operations of other models' chains empty ([What is not ported](#what-is-not-ported)).

**The device profile.** qwen36's chain takes a device profile where the model's shape and checkpoint qualify, as it does
on an NVIDIA card; the profile's feature bits choose between operations of the chain's table. The SYCL table
answers `Q36_GPU_BATTLEMAGE` where the architecture is `bmg` (the Arc B-series, Arc Pro B60 and B70) and no profile
on any other card. Only an Arc Pro B60 was measured. The profile has no request rules; a bit is on where this table has
its operations, they give the bits of the path without a profile, and the B60 decoded no slower with it.

| Feature | What runs | On | Switch |
|---|---|---|---|
| `Q36_SHARED_SWIGLU` | the shared expert's gate, up and SwiGLU in one launch (`matmul_swiglu`) | yes | `COLI_SYCL_FUSED_SWIGLU=0` |
| `Q36_EXPERT_ROUTE` | a row's route over 256 experts on one sub-group with no barrier (`cc_route_256w_k`); the same ids and weights | yes | `COLI_SYCL_ROUTE_FAST=0` |
| `Q36_FUSED_NORM` | a residual's sum or the experts' combine and the norm after it in one launch (`ew_norm`); a 256-wide head norm and the rope after it in one launch | yes | `COLI_SYCL_NORM_PLAIN=1`; `COLI_SYCL_NORM256_FAST=0` keeps the head norm's own launch |

The other bits stay off: their operations are CUDA kernels this table does not have (the flash and long-prefix
attention, the tiled DeltaNet convolution and prepared recurrence, the tiled experts, the dense tiling and activation-cache
choices), or host paths not measured here (`Q36_ASYNC_COPIES`, `Q36_PROMPT_CACHE`). `COLI_SYCL_QWEN36_PROFILE=0`
keeps the chain without a profile, so one binary runs both sides of a comparison; the profile is skipped with `Q36_MTP=1`
and `COLI_DFLASH`, as upstream's profiles are. Two things come with any profile, as on NVIDIA: the first start hashes the
checkpoint's files and keeps a stamp file beside them (`.colibri-qwen36-cuda-checkpoint-v1`), and the chain allocates a whole
prompt chunk's scratch at start (4,096 rows: 1.1 GB on a B60 beside the 35B's expert tier; the later runs measured 1.3 GB of device scratch).

One Arc Pro B60, 1,000 tokens, four rounds with the profile and four without (texts of all eight identical; greedy 128 of
128 and the 320-token score 2.266699 in every configuration; `20261219-chk19-*` for the merged tree):

| | Commands a decode token | Device busy a token | tok/s with | tok/s without, same round |
|---|---|---|---|---|
| no profile | 777 | 11.19 ms | | |
| `Q36_SHARED_SWIGLU` | 777 | 11.20 ms | 84.27 to 84.44 | 84.15 to 84.37 |
| `Q36_SHARED_SWIGLU`, `Q36_FUSED_NORM` | 738 | 11.20 ms | 83.74 to 83.80 | 84.00 to 84.29 |
| `Q36_SHARED_SWIGLU`, `Q36_EXPERT_ROUTE` | 777 | 11.03 ms | 85.32 to 85.52 (84.26 to 84.34 with `COLI_SYCL_ROUTE_FAST=0`) | 83.99 to 84.14 |
| all three | 718 | 10.87 ms | 86.06 to 86.25 | 83.93 to 84.06 |

`Q36_EXPERT_ROUTE`'s route took 11.1 µs a decode row where the general router took 15.0 (40 a token).
`Q36_FUSED_NORM` takes 59 launches a token fewer; it first decoded slower, until `ew_norm` loaded its operands before its
branches (6.86 µs against 4.43 µs for the combine and the norm). Taken onto the branch: **+2.4%, bit-exact** (the merged tree, card 0:
84.55, 84.76, 84.60 without the profile's rows against 86.66, 86.54, 86.60 with it, and 84.35, 84.41, 84.34 with it off; device
wait 9.46 to 9.26 ms a token). Before the profile, two of upstream's fused operations had been ported (`matmul_swiglu` and `ew_norm`):
80 launches fewer a decode forward (103,644 to 93,484 operations in a 128-token run) and +1.5% on 1,000 tokens (84.84 and
84.67 against 83.52, 83.59 and 83.36 tok/s on card 0), the texts identical.

**Where one token's time goes** (one card, commit `708b1806`, 128 tokens; `20261219-prof-*`, see
[Profiling on Intel cards](#profiling-on-intel-cards)): a step takes 11.7 ms and the card computes for 10.9 ms of it (93%); about 850
launches a token; the output head streams at 436 GB/s (the card's memory is rated 456), the other large int8 matrices at 300 to
357 GB/s, the int4 experts at about 450 billion weights a second, and the small launches at the 6 µs floor of a launch. A token
needs about 2.9 billion weights (1.83 GB of int8 and 0.54 GB of int4); at the output head's rate that is 6.5 ms, so about
150 tok/s is the ceiling for one user on one card with these weights, against 76 to 90 now.

## Two cards

A decode token is a chain of 40 layers computed one after the other, so for one user a second card can only add
bandwidth. Three things were done and measured on the B60 machine (Qwen3.6-35B-A3B int4, one user, greedy, lookup
drafts off).

**The old two-card path** (every layer's routed experts joined through the host) ran at one card's speed: 76.40 and 77.24 tok/s on
cards 0 and 1 against 70.2 to 70.9 on one (`20261218-bm-*`), because `q36cc_dm_able` refused the in-frame
expert path whenever the tier had more than one card, so a decode step took 81 frames a forward and spent 3.2 ms a token on
routed experts on the host.

**Stage 0, the primitives.** The pair shares one Level Zero context (`COLI_SYCL_PEER_CONTEXT=1`; the engine sets it itself when
the variable is unset and the split is on). With it, `coli_cuda_pipe_peer_copy` copies card to card, and a kernel on one card can
store into the other card's memory. Direct copy, `test_sycl_peer_copy` (`20261219-peer-copy`, `20261219-chk20-*`): 8 KB (one hidden
state) 13 to 21 µs each way on every pair of the four cards; 1 MiB in 57 to 58 µs between cards 0 and 1 (18 GB/s, PCIe 5.0 x8), 110
µs between cards 2 and 3 (9.5 GB/s, PCIe 4.0 x8) and 89 to 110 µs across the pairs. A flag round trip between two kernels resident
on the two cards (`test_sycl_peer_flag`, cards 2 and 3): 6.3 to 6.4 µs (median; 8.1 µs with 8 KB, 15.5 µs with 40 KB), 26 to 27 µs
with a launch on each side, 150 to 420 µs through the chain's host tasks; no stale word in 2 x 14,000 rounds.

**Stage 1, the experts' split with the join on the device** (`COLI_SYCL_CHAIN_SPLIT=1`, experimental).
Qwen3.6 defaults to host coordination on two SYCL devices. The experts can still run on both GPUs.
An 8,448-token prefill exceeded a peer wait even with oneDNN disabled. Opting in retains the bounded wait
and discards a failed frame. The attention switch does not enable the expert split.
Per layer of a decode step (up to 8 rows) card 0 routes and stores the normalised rows and the routes into card 1's memory
(`peer_put`, a release fence at system scope and a flag), card 1 waits (one work-item spinning with acquire, bounded at 0.5 s, the
failure counted in a host-visible word and the step dropped to the host path), runs its experts and stores their down rows into
card 0's buffer at the same slots (`moe_put`), and card 0 runs its own, waits and sums every slot in rank order: one card's kernels in
one card's order, so the tokens are one card's. `COLI_SYCL_CHAIN_SPLIT=0`, `COLI_SYCL_PEER_CONTEXT=0`, a pair that cannot share a
context, an expert on neither card, or a GGUF's experts keep the host path, said once. Cards 0 and 1 (`20261219-chk21-*`): chain test 382 checks, greedy
128 of 128, score 2.266699, 1.003 frames a forward (81 before), 84.20, 84.20, 84.14 tok/s on two cards against 81.98, 81.56, 81.62 on
one and 68.49, 68.60, 68.58 through the host, the 1,000-token text identical in all twelve runs; the device waits 4.1 ms a token on
two cards against 6.8 on one. Two cards were faster than one for the first time: +3.2% on 1,000 tokens.

With `COLI_SYCL_CHAIN_SPLIT=1`, Qwen3.6 can split experts independently of the output head.
Set `Q36_SYCL_HEAD_SPLIT=0` to keep the whole vocabulary on the first card. Eligible greedy
steps then use the GPU token picker by default. Set `Q36_GREEDY_CARD=0` for host selection.
With `Q36_SYCL_HEAD_SPLIT=1` (the default), a supported split head sends both halves of each
row to the host in vocabulary order. Selection sees all scores and ties go to the lowest
token ID. An ineligible head stays whole. These settings do not enable the two-card chain.

**Stage 2a, the prompt chunk and the head** (`20261219-chk22`). A prompt chunk's routed experts split the same way (`moe_join`:
card 1 runs the grouped GEMMs of its experts' slots and stores its rows into card 0's buffer in slot order, a put of more than 32,768 words
spread over several work-groups; card 0 sums in rank order), and `lm_head` is split by vocabulary (`qt_lmhead_part`: rows
0 to 124,927 on card 0 and 124,928 to 248,319 on card 1, an int8 head on the cards only; card 0 puts the final rows to card 1, each card
runs its half and copies its logits to the host, which joins the halves per row, so the argmax, the sampler, the score and the echo read one card's logits).
Cards 0 and 1: chain test 395 checks, greedy 128 of 128, score 2.266699, `[SYCL]` lines saying what was split and in how many steps,
and the 1,000-token texts identical in all twelve runs. Speed, three rounds:

| Configuration | tok/s, 1,000 tokens | First token |
|---|---|---|
| stage 1, card 0 only | 81.76, 81.70, 81.71 | |
| stage 1, cards 0 and 1 | 84.31, 84.31, 84.25 | 0.42 to 0.44 s |
| stage 2a, card 0 only | 81.52, 81.66, 82.32 | |
| stage 2a, cards 0 and 1 | **90.75, 90.44, 90.56** | 0.21 to 0.24 s |

The device wait a token is 6.4 to 6.9 ms on one card and 3.4 to 3.5 on two (stage 1: 3.9 to 4.0); 895 operations a forward and 1,003
frames for 1,000 forwards. **Two cards are 10.7% faster than one on the 1,000-token figure** (90.6 against 81.8) and 7.5% faster than
stage 1. On a 928-token prompt with 32 new tokens, two rounds each in the same order: 28.0 and 29.0 tok/s (one card, stage 1), 15.7 and 15.7
(two cards, stage 1; first token 1.66 s), 29.2 and 28.3 (one card, stage 2a), 30.1 and 29.1 (two cards, stage 2a; first token 0.72 to 0.76 s
against 0.69 to 0.73 on one card). On the PCIe 4.0 pair (cards 2 and 3) the worker's three rounds were 90.15, 90.00 and 90.63 tok/s
(`20261219-two2-logs`). The split is bimodal on the host's share of each token in some rounds of stage 1 (86.5 or 81.8 tok/s on
cards 2 and 3); the cause was not identified and it did not show in the six rounds of stage 2a.

What is left: stage 2b, the dense half of each layer (the projections by output columns and the recurrence and attention by head, with the
residual row handed over once a layer; bit-exactness forbids splitting a product's input dimension, so `out_proj` needs every head's output
gathered, 3 to 4 one-way stores a layer, about 2 ms a token if launched and about 0.5 ms as resident-kernel flags); the host's launch count
(895 operations a forward against 690 on one card); card 0 holds a second copy of its `lm_head` half (0.24 GB) until a tensor view exists, and the
placement budget does not count the halves. The design is in `design/two-cards.md` of the measurement log.

**Four cards.** The automatic placement used to spread the trunk over all the cards, which turned the chain off: four cards ran at 7.56 and 7.86 tok/s,
ten times slower than one, with 122 to 127 ms a step. The rule that keeps the trunk on the first card now holds for any number of cards, when the trunk
fits beside that card's share of the experts and every expert keeps its card (`expert number % cards`): **73.68, 73.39, 73.25 tok/s** on four
cards (first token 0.20 to 0.21 s, 128 of 128, score 2.266064), three cards 75.49, and two cards 76.12 and one card 74.89 unchanged (`20261219-place4-*`).
Four cards do not win for one user, because one user's tokens are one card's work; the stage-2a split is for two cards. For several users, one
engine a card scales linearly (next section). A
copy between cards costs about 30 µs for a hidden state round trip, half of a layer's whole expert work (62 µs), so splitting a layer's experts
across cards through copies cannot win for one user (measured: two cards 76 to 78, four 73 to 74, one 75 to 79 before the device-side join);
only work much longer than that is worth splitting: the output head, 1.17 ms a token (done in stage 2a).

## Several users

An engine serves one user at a time. With one engine a card, each pinned to 14 cores of its card's half of the CPU, 1,000 new tokens each, started
together (`20261219`, run E4): one user on card 0 79.02 tok/s; two users on cards 0 and 1 82.83 + 78.63 = **161.5 tok/s**; four users on
four cards 80.33 + 78.75 + 77.24 + 76.74 = **313.1 tok/s** (3.96 times one card), first token 0.16 to 0.39 s. A front end that spreads users over
the engines is not written. On a Data Center GPU Max, in November: eight requests at once on one card (8 KV slots) 208 tok/s with every text the
request's alone, and two cards with one engine each and sixteen requests 413 tok/s (measured on the branch then current, commit `e31af166`).
With several slots the engine drafts nothing, keeps no prompt-end snapshot, parks nothing and reuses no attention-only prefix.

## Engines on Intel cards

| Engine | State on Intel |
|---|---|
| `qwen36` (Qwen3.6-35B-A3B) | **Qualified on the Arc Pro B60**, one to four cards: greedy 128 of 128 against the B60 reference, score 2.266699, the chain, the Battlemage profile, the two-card split, MTP and lookup drafts. Qualified on a Max 1100 in November (native, API, quality and colibench accepted; automatic placement) |
| `qwen38` (Qwen3.8-Flash-Next-FP8) | **As measured on the Max 1100 in November**, none of it re-run on the branch since the rebase: the trunk on the CPU, the FP8 experts on the card, the card's kernels adding in the CPU's order (the hybrid below). Its link line takes the SYCL objects; not measured on a B60. The native default (trunk on the card) failed the greedy quality gate (0.3288) and stays off |
| `colibri` (GLM-5.2 and GLM-5.3) | Max 1100, November: native and full host pin, API and the complete Light benchmark passed; a hybrid CPU and card engine, no device chain. Not re-run |
| `glm53` (GLM-5.3-Flash), `kimi_k3`, `deepseek_v41`, `mimo`, `ergo`, `qwenimage` | The Makefile's link line takes the SYCL objects; the chain ops of their models are empty, so each takes its CPU or per-matrix path. `kimi_k3`, `deepseek_v41` and `mimo` were built with the merged tree in November (with `colibri`, `qwen36` and `qwen38`); no measurement of any of them on Intel |
| `deepseek_v4`, `inkling` | **Do not build with `SYCL=1`.** Their backends are `backend_cuda_dsv4` and `backend_cuda_ink`, and the SYCL arm links neither. A SYCL port of DeepSeek V4 exists in the fork's `MIGRATION.md` sections 25 to 29 and is not part of this backend |
| `olmoe`, `laya`, `gliner_decide` | **Do not build with `SYCL=1`.** Their link rule takes only `backend_loader.o`, `backend_cuda.o` and `cuda_chain.o`, names a SYCL build does not have, so no `coli_cuda_*` entry point is found |
| `hy4_flash` | **Does not link with `SYCL=1`**: it calls `coli_cuda_hy4_attention`, which the SYCL backend does not define, and the Hy4 chain's ops are empty |

The vision tower's attention is not offered (`coli_cuda_vision_attention` answers 0; the CPU computes it). The entry points that upstream's CUDA backend gained after the
migration and that have no SYCL implementation answer as an older backend does (`c/sycl/coli_sycl_absent.cpp`): the ledger's
notes, address translation, the int4 arena's upload by address, a GGUF matrix by ranges of rows, the vision tower's linear and block calls.

**Qwen3.8 on the Max** (173 GB, split between the CPU and the card: the trunk on the CPU, all 24,576 FP8 experts in RAM and the 9,609 most
used on the card; measured on a Max 1100 in November 2026 at commit `e31af166`, not re-run since). With the CPU-order kernels
(`COLI_SYCL_F8_CPU_ORDER=4`, `COLI_SYCL_F8_HOST_SILU=1`, `Q38_TIER_RANK_ORDER=1`, trunk on the CPU): decode of a repeated question 19.4 tok/s (9.3 for
the setup the work started from); decode after a new 3,080-token prompt 9.0 to 10.5 tok/s (4.0 to 4.3 before); first token of a 3,080-token prompt
80 to 90 s (139 to 147 s before); four conversations 28.0 tok/s in all (22.8 before); teacher-forced NLL on the CPU engine's own greedy answers 0.3030
and on human text 2.6323, the CPU engine's own scores to every printed digit (the limit set for GPU paths: 0.3052 and 2.6508). These settings change the bits against
the code's default, towards the CPU's, and apply only where every card is a Max.

## Measured defaults per card family

A switch the environment leaves unset takes the value measured best where such a measurement exists; an explicit value always wins, and
`COLI_PLATFORM_DEFAULTS=0` keeps every code default.

**Arc Pro B60** (PCI id `8086:e211`, December 2026):

- The expert arena is on when the host's full expert tier is active. With two or more B60s the automatic placement keeps the complete dense trunk on
  the first card whenever every expert still fits on its own card; other geometries, incomplete offers, streamed experts and other cards keep the general
  placement. `COLI_PLATFORM_DEFAULTS=0` disables both choices; an explicit `COLI_SYCL_EXPERT_ARENA` or `COLI_PLACE` controls them, and `COLI_SYCL_CHAIN=0` or `QT_HOME=layer` also prevents the co-location.
- The Battlemage profile (above) is on for qwen36.
- The launcher's plan for a Qwen3.6 run with a card sets `OMP_PROC_BIND=close`: an unbound CPU team made two-card runs bimodal (83.91 then 65.63 tok/s to the
  hundredth; 84.52, 82.36, 83.80 and 13.86 in four more), and a bound team was stable in all seven runs (`20261219-chk5-c-*`, `chk7-*`, `chk9-c-*`). A card run does not
  re-exec through the engine's own OpenMP tuning, so nothing binds the team unless the environment does.
- The gateway's context budget on a card is the smaller of the host's memory and the free memory of the smallest card in the run: 65,536 tokens on a B60 (2.7 GB
  of float32 state) instead of 262,144, so that all 10,240 experts stay resident (allowance 20.4 GB; at 262,144 it was 16.6 GB and 9,006 experts resident, 298 promoted during a 400-token reply).
  `--ctx` and `Q36_MAXT` still win.
- `coli tune` on a card holds lookup drafts and expert promotion still (`COLI_LOOKUP=0`, `COLI_SYCL_CHAIN_PROMOTE=0`), so that candidates compare speeds: with them on, a
  thread count was disqualified for "changing the tokens" that the drafts and the promotion had changed.
- The Max defaults below do not apply to a B60 (they are keyed to the card family).

**Data Center GPU Max** (Max 1100, 2026-11-18 and 19, commit `e31af166`; they apply only where every card the process opens is a Max, only to switches left unset, and leave the output bits as
they are unless noted):

| Where | Switch | Unset on a Max (code default elsewhere) | Measured |
|---|---|---|---|
| backend profile | `COLI_SYCL_ATTN_GROUPED_PLAIN`, `COLI_SYCL_ATTN_GROUPED_VEC`, `COLI_SYCL_DNREC_PROMPT_SG`, `COLI_SYCL_GEMV_XPAD`, `COLI_SYCL_MUX_BATCH` | `32`, `2`, `16`, `2`, `15` (`0`, `0`, the context's, `1`, `0`) | together: Qwen3.6 first token of a 32K prompt 119.9 to 26 s; eight conversations 2.63 times one |
| backend profile | `COLI_TRUNK_PROBE` | `0` | a start beside a busy card fell back to the CPU in 4 of 8 pairs of starts |
| qwen38, where its FP8 tier starts and every card is a Max | `COLI_SYCL_F8_CPU_ORDER=4`, `COLI_SYCL_F8_HOST_SILU=1`, `COLI_SYCL_SILU_CPU=1`, `Q38_TIER_RANK_ORDER=1`, `Q38_TRUNK_GPU=0`, `Q38_KV=f16`, `Q38_MTP=0`, `COLI_LOOKUP=0` | the qualified hybrid; these change the bits towards the CPU's | warm decode 16.8 to 19.1 tok/s against the same switches set by hand |
| | `COLI_SYCL_EXPERT_ARENA=2`, `Q38_PREFILL_BATCH_ROWS=128`, `Q38_PREFILL_WORKSPACE_MIB=2048`, `Q38_PREFILL_GPU=1`, `Q38_PREFILL_GPU_BALANCE=1` | the tier settings those were measured with | first token of a 3,080-token prompt -9%; four conversations +23% |
| the load (qwen36) | `COLI_SYCL_EXPERT_ARENA`, `COLI_EXPERT_PAGECACHE`, `COLI_SYCL_DENSE_CACHE` | `2`, `1`, `1` (`0`) | expert warm start 9.5 to 11.5 s to 1.25 s on a restart; trunk phase 4.8 to 1.1 s with the file `canonical.qc`; texts and both losses identical |
| every engine `coli` starts for Qwen3.6 on Max cards | `UR_L0_USM_ALLOCATOR`, `SYCL_PI_LEVEL_ZERO_USM_ALLOCATOR` | `1;32M;device:4M,4,256M` | warm start 11.5 to 3.9 s alone |
| `coli serve` | `--kv-slots` | `8` for Qwen3.6-35B-A3B on a SYCL engine where every Intel GPU is a Max | 207 tok/s at eight requests against 79 for one |

The engine prints each value it takes (`[SYCL] <switch> unset: ...`). The multi-CCS mode (`ZEX_NUMBER_OF_CCS=0:2`) is not a default: two gateways on one card in that mode
served sixteen requests at 285 tok/s against one gateway's eight at 208, with every text the request's alone, but one engine on half a card has a prompt pass about 1.8 times
longer.

Sub-group widths: 32 on the Max and 16 everywhere else, each only where the card offers it; `COLI_SYCL_SG=16|32` overrides, `COLI_SYCL_XMX=0` brings back the warp and block kernels
on every prompt-row site, and the per-kernel widths (`COLI_SYCL_GEMV_SG`, `COLI_SYCL_MOE_SG`, `COLI_SYCL_DNREC_SG`, `COLI_SYCL_ATTN_SG`) default to 16 on a Max where the profile's 32 would
otherwise apply. Every switch is described in [ENVIRONMENT.md](ENVIRONMENT.md) and in
[c/sycl/README.md](../c/sycl/README.md#run-time-knobs).

## Switches that exist only on Intel cards

The rows for `COLI_SYCL_LIST`, `COLI_SYCL_XMX`, `COLI_SYCL_QWEN36_PROFILE` and `COLI_SYCL_PEER_CONTEXT` are in [ENVIRONMENT.md](ENVIRONMENT.md#names-on-a-sycl-build). The others are read by the backend itself
(each logged on stderr with a `[SYCL]` prefix when it cannot be honoured); the full table with its measurements is in the developer's notes, [c/sycl/README.md](../c/sycl/README.md#run-time-knobs).

| Switch | Values | What it does |
|---|---|---|
| `COLI_SYCL_SG` | `16`, `32` | the sub-group the warp-32-style kernels run at, where the card offers it; default 32 on a Max and 16 elsewhere |
| `COLI_SYCL_PROFILE` | `pvc`, `bmg`, `lnl`, `ptl`, `arl`, `mtl`, `dg2`, `wcl`, `xelp`, `gen9`, `generic`, each optionally `-sg16` or `-sg32` | take that architecture's decisions on this card; an unknown name is logged and ignored |
| `COLI_SYCL_PROFILING` | `1` | create the queues with event timestamps (Level Zero timestamps every command of such a queue); off by default |
| `COLI_SYCL_FRAME_PROF` | `1`, `2` | the chain's frame profile: every command timed from its event, booked per op kind and per frame, printed at shutdown; `2` prints one frame command by command. The wall time under it is not the production wall |
| `COLI_SYCL_MM_ROWS` | `auto`, a row cap, `0` | bounds legacy dense matmul launches to `INT_MAX` work-items by rebasing whole rows; per-row arithmetic is unchanged |
| `COLI_SYCL_XMX_TM`, `_MOE_TM`, `_MOE_DN_TM`, `_ATTN`, `_ATTN_K`, `_S8` | see [ENVIRONMENT.md](ENVIRONMENT.md) | the matrix engines' tile and the two opt-in paths (XMX prompt attention and int8 prompt activations), both off because they measured slower or changed the perplexity |
| `COLI_SYCL_F8_CPU_ORDER`, `COLI_SYCL_F8_HOST_SILU`, `COLI_SYCL_SILU_CPU` | `0` to `4`, `0` or `1` | Qwen3.8's FP8 experts computed in the CPU's order so that the output does not depend on which experts the card holds; on in qwen38's measured defaults on a Max, off elsewhere; they need FP64 |
| `Q38_TIER_RANK_ORDER` | `0`, `1` | Qwen3.8's host-side merge of the CPU's and the card's experts in router rank order |
| `ZES_ENABLE_SYSMAN` | `1` | Level Zero's sysman, which the free-memory query needs; the backend sets it before its first runtime call |

## Decode, drafts and the CPU side of a card run

All measured on the B60 machine, one user, unless the row says otherwise.

- **Lookup drafts** (`COLI_LOOKUP=1`) gave no gain on the reference prompt (76.77 tok/s on 128 tokens; 83.39 against 79.02 with them off on 1,000, one run each), because the prompt has no repeated passages; the output was correct.
- **The model's own MTP head** (`Q36_MTP=1`, a one-layer draft head converted from the source shards into a second copy of the model): one draft a step 94.55, 95.41, 95.04 tok/s against 84.72, 84.65, 84.73 plain
  (+12%), 70.3% of drafts accepted, the text equal to plain decoding's. At three drafts, after the fix below: 102.78 and 101.56 tok/s against 84.69 plain, 2.17 tokens a forward, 65.4% accepted, text equal to plain decoding's;
  the first token takes 1.2 s with the head against 0.15 (not yet fixed).
- **The multi-row rule.** Every multi-row path (lookup drafts, MTP at any depth) must give plain decoding's bits. A verify of three rows or more handed the DeltaNet convolution and recurrence a table of device addresses
  for the copy of the ring and the state after each row (`snap_n`) and the first SYCL port ignored it, so a rejected draft's rollback swapped in stale state: 6 of 128 tokens right at depth 3. Fixed; the chain test runs every op at 2, 3, 4 and 8 rows against one-row
  steps, bit for bit (349 checks), and depths 3 and 7 give 128 of 128 (`20261219-chk15-*`).
- **The CPU engine on the same machine** (`ARCH=sapphirerapids`, exact arithmetic `COLI_DENSE_IDOT=0`, no card): 6.1 to 6.5 tok/s with a first token of 7.5 to 8.3 s at the baseline settings; `Q36_PRELOAD=1` also in a one-shot run
  (the engine starts the loaders and waits for them) 22.10 tok/s and a first token of 0.49 s; one thread per real core instead of 18 threads, and the memory spread over both memory nodes (`COLI_NUMA=1`): 43.42 tok/s; 30 threads with the spread
  **46.88 to 47.92 tok/s**, 128 of 128, score 2.260724 (the CPU reference). The CPU is limited by memory traffic: VTune `uarch-exploration` shows useful work in 6.2% of pipeline slots, 91.6% back-end bound, 62.2% memory bound; PCM measured 82 to 85 GB/s read on
  four channels (2.6 GB a token). AMX cannot help these kernels.
- Switching the CPU's governor from `powersave` to `performance` made one-card decode 7% faster on short runs (74.54, 75.83, 76.12 against 70.26, 70.85, 70.68 tok/s) and removed most of the run-to-run spread; it was left as found.

## Profiling on Intel cards

What ran, on the B60 machine, with the setting that opens the counters (`kernel.perf_event_paranoid`, `kernel.yama.ptrace_scope`, `dev.xe.observation_paranoid` lowered; the installer's package for VTune's sampling
modules loaded). Tracing slows the host side (75 tok/s becomes 47.5 under unitrace and 53.6 and 52.9 under VTune), so times per kernel come from the tools and the token time from an un-profiled run.

| Tool | What it showed (card 0, 128 tokens, commit `708b1806`) |
|---|---|
| Engine counters, un-profiled (`20261219-place4-gpu0-gen-r1`) | A step takes 11.7 ms; the host waits for the card 9.39 ms of it; one frame of about 800 operations a token |
| `COLI_SYCL_FRAME_PROF=1` | The chain's own frame profile: commands booked per op kind and per frame, printed at shutdown as `[SYCL] frame profile`. 718 commands and 10.87 ms of device busy time a decode token with the Battlemage profile |
| unitrace 2.4.1, `-d -h -v` (`20261219-prof-unitrace-dh-gpu0`) | About 850 kernel launches a token (3.2 µs of host time each under tracing); kernel time on the card adds up to about 10.9 ms a token |
| VTune 2026.6 `xpu-offload` with host sampling (`20261219-prof-vtune-xo-gpu0-r2`) | In a decode second the card computes for 0.73 to 0.75 s; 98 small copies in 1.5 s; one host thread busy all the time, mostly inside the driver waiting for the card. The 20.5 GB of copies and the 18 CPU-seconds in `qw_quantize` belong to the load |
| VTune 2026.6 `gpu-hotspots` (`20261219-prof-vtune-gh-gpu0`) | Decode average: execution units active 17%, stalled 38% (waiting for memory), idle 45%; thread occupancy 38%. The one kernel long enough to be sampled alone, the output head: stalled 52%, idle 20%, occupancy 70%, 329 GB/s read |
| VTune `hotspots` and `uarch-exploration`, Intel PCM | The CPU engine's profile above (memory bound) |

**The card is the limit for one user.** By kernel (time on the card a token; bytes are the weights the kernel reads): the DeltaNet input projection 30 launches, 68 µs each, 2.04 ms, 343 GB/s;
routed experts gate and up 40 launches, 38 µs, 1.53 ms; routed experts down 40, 24 µs, 0.96 ms; the output head 1 launch, 1,166 µs, 1.17 ms at **436 GB/s**; each layer's output projection 40, 28 µs, 1.12 ms, 300 GB/s; the DeltaNet state update 30, 34 µs, 1.03 ms;
about 100 matrices of 1 MB at 6.2 µs, 0.62 ms (the floor of a launch, not memory); the router 40, 15 µs, 0.60 ms; the attention query projection about 10, 47 µs, 0.48 ms;
about 470 other small kernels, about 0.9 ms. Total about 850 launches and 10.9 ms, 2.37 GB a token, 180 GB/s on average. The 4.4 ms between that and the 6.5 ms ceiling is spread thin; no single fix is large. The launch
cost on the Max measured in November: 2.2 µs of host time for a queued launch, 0.64 µs between back-to-back kernels, 2.9 µs for a one-work-group kernel; launch overhead is not what bounds decode there, the kernels' own durations are.

unitrace 2.4.1 was built from source from `intel/pti-gpu` (commit `2e8037e`). Hardware counters (unitrace's `--metric-query`
and stall sampling) were not run; unitrace and VTune on two and four cards were not run.

## Not measured on Intel

Prefill and the first token under the Battlemage profile; long contexts beyond a 928-token prompt on the B60; three cards (the first runs of the old path: 17.6 tok/s, chain off, before the trunk rule); MTP in the launcher's plan; the Vulkan
comparison on the same card; this branch on a Max 1100 (the November Max numbers above are the branch's predecessor); the other 35 models of the test list.

## What is not ported

The SYCL chain table has 78 entries left empty (`nullptr`) in `c/sycl/chain_sycl.cpp`, counted from the table in the order of `cuda_chain.h`. An engine that asks for an empty op finds it
missing and keeps its other path, so none of these is an error, but each is a path that does not run on the card. The five peer ops (`peer_ok`, `peer_put`, `peer_wait`, `moe_put`, `moe_join`) are implemented here
and left empty in the CUDA table.

| Used by | Empty ops | Count |
|---|---|---|
| DeepSeek V4.1 and V4 | `mhc`, `ds_attn`, `ds_rope`, `ds_compress`, `ds_score`, `ds_cand`, `ds_topk`, `ds_engram`, `ds_round`, `ds_swiglu` | 10 |
| GLM-5.2 and GLM-5.3 | `kda_conv`, `kda_rec`, `mla_core`, `mla_rope`, `mla_lnorm`, `mla_hgemv`, `mla_hgemv_q8`, `mla_lat16`, `dsa_pool_keys`, `dsa_pool_select`, `dsa_select` | 11 |
| Inkling and Inkling-2 | `sconv`, `relattn`, `ink2_mix`, `ink2_clip`, `ink2_dconv`, `ink2_caps`, `relattn_pb`, `ink2_kv_put`, `relattn_kv16`, `sconv_rows`, `ink2_dconv_rows`, `relattn_rows`, `ink2_kv_put_rows` | 13 |
| Hy4-Flash | `hy4_hc`, `hy4_engram`, `hy4_rope`, `hy4_kv`, `hy4_put`, `hy4_pool`, `hy4_sel`, `hy4_attn` | 8 |
| Kimi K3 | `ares_mix`, `situ` | 2 |
| DFlash2's drafter | `dflash`, `dfconv`, `dftopk`, `dftap` | 4 |
| Qwen3.8's chain | `wait_host_if`, `mark`, `matmul_multi`, `buf_view`, `side_begin`, `side_end`, `side_join`, `route_dup`, `moe_sum_wait`, `norm_half`, `norm_q`, `write_rep`, `apply_norm_q`, `norm_rope`, `kv_store`, `router_route`, `moe_xq` | 17 |
| Qwen3.6's chain (optional fast paths) | `swiglu_pair_codes`, `fetch_at`, `fetch_wait_at`, `fetch_done_at` (a second staging bank) | 4 |
| Qwen-Image | `attn_full`, `vae` | 2 |
| Ergo | `ergo` (the squared-ReLU capability probe) | 1 |
| Prism | `hadamard` | 1 |
| Graphs (CUDA graph capture and replay) | `graph_begin`, `graph_end`, `graph_launch`, `graph_free`, `graph_scratch` | 5 |
| **Total** | | **78** |

Beside the empty ops:

- **The DeepSeek V4 and Inkling backends** (`backend_cuda_dsv4`, `backend_cuda_ink`) have no SYCL counterpart, so those two engines do not build with `SYCL=1`.
- **OLMoE, Laya and GLiNER2.5-Decide** do not build with `SYCL=1`: the CUDA build runs them as chains of their own, and the SYCL arm's link rule gives them no backend.
- **Hy4-Flash** does not link: `coli_cuda_hy4_attention` is not defined.
- **Graphs**: the chain's frames are never captured and replayed; every command is submitted on the in-order queue. The host's launch count is the limit in several measurements here (895 operations a forward on two cards against 690 on one).
- **The vision tower's attention** and the weak "absent" entry points listed above.
- **Programmatic dependent launch** (`COLI_CUDA_PDL`), which overlaps a kernel's start with the end of the one before on NVIDIA cards, has no counterpart here.
- **Ledger** per-launch accounting (`LEDGER_OUT`) is not kept by this backend.
- **Qwen3.8's fixed-row precision work** (the Max numbers above) is a CPU-order hybrid; the native default on the card is rejected by its quality gate.
- **Fused operations of Qwen3.6's CUDA profiles** for NVIDIA that need kernels this table does not have: the flash and long-prefix attention, the tiled DeltaNet convolution and the prepared recurrence, the tiled experts, the dense tiling and
  activation-cache choices, `Q36_ASYNC_COPIES`, `Q36_PROMPT_CACHE`.
- **Several cards beyond two for one user**: the split is a two-card design; four cards run the trunk on one card and the experts on all four.

## Notes and limitations

- The same models on the CPU and the card, one machine and one method, in the Intel section of [gpu-parity.md](gpu-parity.md#the-same-question-on-intel-cards-sycl).
- Qualified means one model on one card family: Qwen3.6-35B-A3B on the Arc Pro B60. The measurements do not qualify other model variants, other Battlemage cards, or contexts beyond those named.
- The card and the CPU produce different text (82 of 128 tokens equal), by the int4 experts' summation order, as on CUDA. The card's text is the same on every card of the B60 machine (128 of 128 against the reference on cards 0 to 3).
- fp32 division and square root in the kernels are the device compiler's OpenCL-precision ones (2.5 to 3 ulp); every "same bits" pair of kernels computes its shared values through one shared subroutine.
- One card varied more in the first runs on the bare-metal machine than in a guest (68.9 to 76.3 tok/s against 76.3 to 76.8); the CPU governor `powersave` was the first lead and 7% of it was shown (above).
- The B60 has no Xe Link; cards talk over PCIe. The card's own PCIe function reports `2.5 GT/s x1` (its internal bridge); the real link is read on the card's upstream port.
- A card run's gateway at the default context of 262,144 tokens keeps room on the card for the whole context and leaves experts on the host (see the measured defaults); the launcher now sizes the context to the card.
- The tune's sweep and `coli bench` are launcher features that work with the card: `coli bench` scores every family whose engine reads out the prompt's positions (qwen36, mimo, ergo) through the private gateway; HellaSwag on 20 items gave 75.0% acc and 80.0% acc_norm on the card (126 s in all)
  and the same accuracies on the CPU (75 s). The card scores slower than the CPU there, because the prompt read-out goes through the output head one row at a time.
- Gaps found and left open on Intel cards: a front end that spreads users over one engine a card; MTP in the launcher's plan; the first token's wait with MTP; stage 2b.
- CUDA's lossless compressed expert tier (DietGPU) and the CUDA graphs are NVIDIA-only.

## Reproducible checks without a model

```bash
cd c
make sycl-profile-test                       # host only: the profile's decisions over fake property sets
make sycl/tests/test_sycl_hello SYCL=1       # builds in seconds; --device N runs one kernel on that card, bit-checked
make sycl-test SYCL=1                        # builds the GPU tests (sycl_chain_test, sycl_backend_test, every sycl/tests/*.cpp)
make sycl-chain-check SYCL=1                 # runs the chain test (needs a card)
```

`sycl_chain_test --device 0,1` checks every op of the chain against the CPU, bit for bit (395 checks with the two-card split, 365 on one card; the multi-row ops at 2, 3, 4 and 8 rows, the two-card
section at 1, 3 and 8 rows and a 40-row chunk over 200 rounds, and a wait that nobody ends returning after 500 ms with the error counted). The developer's notes (the files, the tests, the device-profile rules) are in
[c/sycl/README.md](../c/sycl/README.md).
