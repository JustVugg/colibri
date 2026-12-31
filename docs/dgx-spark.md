# NVIDIA DGX Spark (GB10) and other unified-memory CUDA boards

The GB10 in the DGX Spark (and the ASUS Ascent GX10, the Dell Pro Max with GB10) is an
Arm CPU and a Blackwell GPU (sm_121, 48 SMs) on one 128 GB LPDDR5x pool. The GPU reads
that memory at about 242 GB/s from its own allocations and about 163 GB/s from ordinary
host memory, through the host's page tables (ATS). colibri runs there with CUDA and
treats the shared pool as one budget.

## Getting started

From a release, the Linux arm64 terminal bundle picks the CUDA engine package for the
GB10 by itself:

```bash
tar xzf colibri-terminal-<version>-linux-aarch64.tar.gz
colibri-terminal-<version>-linux-aarch64/bin/colibri launch
```

The package (`colibri-engine-<version>-linux-aarch64-cuda13-<engine>`) carries SASS for
sm_90 (GH200), sm_100 (GB200), sm_110 (Jetson Thor) and sm_121 (GB10) and a compute_90
PTX, with the CUDA runtime linked in: the NVIDIA driver (580 or newer) is all it needs.

From source, the toolkit that DGX OS ships (`/usr/local/cuda`, 13.0) builds every engine
for the GB10 alone, in about three minutes:

```bash
cd c && make -j20 qwen38 qwen36 inkling CUDA=1
```

`CUDA_ARCH=portable-arm` builds the release's set of architectures instead.

## How the memory is split

On a card of its own the expert tier fills the VRAM and the RAM caches fill the RAM.
On a GB10 they are the same memory, so with automatic budgets:

- what is free is what the host can give back (MemAvailable), the page cache included
  (`cuda_uma.h`): `cudaMemGetInfo` reports the kernel's MemFree there, and after a
  model's files were read a GB10 with 100 GB available said 12-38 GB free, which sized
  Inkling-2-Mini's tier to 1,945 of its 3,072 experts and left DeepSeek V4 Flash REAP's
  resident experts in a cache;
- the plan keeps the system its share (4 GiB, or 4% of the memory if more:
  `UNIFIED_SYSTEM_GB`, `UNIFIED_SYSTEM_FRACTION` in `resource_plan.py`), and the RAM
  cache at least 32 expert slots a layer (`UNIFIED_RAM_SLOTS`) before the GPU's tier
  takes the rest;
- the CUDA tier of the engines that share it (GLM-5.3-Flash, MiMo, Inkling, Kimi,
  DeepSeek V4.1) takes the plan's share of the pool (`CUDA_EXPERT_GB`) where it took a
  quarter of what the RAM cache left: GLM-5.3-Flash UD-IQ2_XXS 4-6 -> 15 tok/s; with the
  arena's rounding beside the experts (`card_round_bytes`) every one of its 12,096 is on
  the card, where 94 of them stayed off and no layer could run its experts in the
  chain's frame;
- where every expert fits, the tier's allowance carries the room the engine needs beside
  them (its trunk on the card, the arena's rounding, a prompt chunk's slots:
  `card_extra_bytes`); cut at the experts' own size, 550 of Qwen3-Coder-30B UD-Q3_K_XL's
  6,144 experts stayed on the CPU;
- a DFlash2 drafter (its weights, its context cache, a ring of 8,192 positions where it
  has a sliding window, a prompt segment's rows) and the prefix store's budget come out of the pool before the tier
  is sized; qwen38's CUDA chain keeps no page-locked host pool there (the card reads the
  RAM cache where it is, and a pool was a second copy of those experts), and stops the
  RAM caches from growing at the system's share;
- the tier's allowance includes the chain's own memory (its K/V mirrors and scratch),
  which the plan's number did not;
- int4-g64 experts sit in one arena a device, 2.64 MB an expert of Qwen3.8-Flash-Next
  where six allocations each took the allocator's rounding (3.33 MB): every one of its
  24,576 experts fits with the shared pool split this way.

An explicit `--ram` or `--vram` keeps its number.

## Experts that are not on the card

A model larger than the memory streams experts from the disk into the RAM cache (the
GB10's NVMe reads 10-12 GB/s in expert-sized reads, 0.7 ms each at a queue depth of
one). The GPU reads the RAM cache where it is, so the CPU is left with the disk:

- qwen38's chain hands a decode step's missed experts to the GPU by their addresses in
  the RAM cache (`COLI_CUDA_CHAIN_LATE`, on where the device reads host memory as it is:
  `coli_cuda_device_ats`; `0` keeps the CPU's step): the host only reads them from the
  disk and writes their addresses, and the GPU waits for the host only at a layer whose
  routes have such an expert;
- the engines on the shared CUDA tier (GLM-5.3-Flash, MiMo, Inkling, Kimi, DeepSeek V4.1)
  hand it a decode step's experts that are in their RAM cache but not on the card through
  tensors over the cache's bytes (`COLI_VK_TIER_ATS`: a GGUF's blocks, int8, int4 pairs,
  MXFP4, FP8); the CPU keeps
  the ones it still has to read from the disk, whose reads run while the GPU computes
  the rest.

## Measured

colibri on one GB10 (DGX OS, driver 580.178, 2026-12-12). Decode in tokens a second
over 256 tokens of a short story and of a Python function (the second of two runs),
prompt speed on a 10.6K-token prompt; 32K context, 128K for Qwen3.8-Flash-Next. Drafts:
the model's MTP head, a DFlash2 drafter, or the n-gram lookup (no draft model).

| Model | Drafts | Story | Code | Prompt |
|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL | MTP | 70-71 | 110-111 | 2,436 |
| Qwen4-35B-A3B UD-Q4_K_XL | DFlash2 | 58 | 110-119 | 2,464 |
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS | MTP | 81-83 | 132-140 | 2,416 |
| Qwen4-35B-A3B FP8 + int4-g64 experts | MTP | 76-80 | 118-128 | 2,029 |
| Qwen4-35B-A3B FP8 + int4-g64 experts | DFlash2 | 60-62 | 127-131 | 2,079 |
| Qwen3.8-27B UD-Q4_K_XL | MTP | 18-21 | 32-34 | 858 |
| Qwen3.8-27B UD-Q4_K_XL | DFlash2 | 18 | 52 | 884 |
| Qwen3.8-27B UD-IQ2_XXS | MTP | 35-37 | 57-60 | 445 |
| Qwen3.8-Flash-Next UD-IQ2_XS | MTP | 48-49 | 67-68 | 983 |
| Qwen3.8-Flash-Next UD-IQ2_XS | DFlash2 | 42 | 85-86 | 1,011 |
| Qwen3.8-Flash-Next UD-IQ3_XXS | MTP | 44-46 | 68-70 | 1,001 |
| Qwen3.8-Flash-Next UD-IQ3_XXS | DFlash2 | 40-41 | 78-84 | 1,274 |
| Qwen3.8-Flash-Next FP8 + int4-g64 experts | MTP | 43-46 | 62-65 | 842 |
| Qwen3.8-Flash-Next FP8 + int4-g64 experts | DFlash2 | 37-40 | 65-69 | 848 |
| Qwen3.8-Flash-Next UD-Q6_K_XL (169 GB, streamed) | MTP | 31-33 | 40-45 | 668 |
| Qwen3.8-Flash-Next UD-Q6_K_XL (169 GB, streamed) | DFlash2 | 27-28 | 49 | 462 |
| Qwen3.6-35B-A3B int4-g64 | lookup | 67-68 | 74 | 3,930 |
| Qwen3-Coder-30B-A3B UD-Q4_K_XL | lookup | 73 | 73-77 | 2,570 |
| Qwen3-Coder-30B-A3B UD-Q3_K_XL | lookup | 79 | 85 | 2,280 |
| Qwen3-Coder-30B-A3B int4-g64 | lookup | 74-81 | 83 | 2,298 |
| Flint UD-Q4_K_XL | lookup | 73-74 | 74-77 | 3,095 |
| Flint UD-Q3_K_XL | lookup | 75-78 | 80 | 3,137 |
| Inkling-2-Mini UD-Q4_K_XL | none | 27-28 | 27-28 | 826 |
| Inkling-2-Mini UD-IQ2_XXS | none | 32-33 | 33 | 731 |
| Inkling-2-Mini, int4-g64 experts | none | 25 | 25 | 812 |
| Ternary-Bonsai-2-4B Q2_0 | lookup | 113-115 | 134 | 4,245 |
| Ternary-Bonsai-2-9B Q2_0 | lookup | 67-68 | 80-81 | 2,983 |
| Ternary-Bonsai-2.5-27B Q2_0 | MTP | 35-36 | 58-61 | 965 |
| GLM-5.3-Flash UD-IQ2_XXS | MTP | 19.1-19.3 | 27.3 | 355 |
| GLM-5.3-Flash UD-IQ2_XXS | none | 16.5 | 16.5 | 356 |
| DeepSeek V4 Flash UD-Q2_K_XL (all on the card, the GGUF chain) | none | 17.2-18.1 | 17.6-18.0 | 393 |
| MiMo-V2.6-Flash-MOPD IQ2_XXS (103 GB of experts, 87% on the card) | none | 10.2 | 12.7 | 142 |
| MiMo-V2.6-Flash FP8 (official, streamed; int8 dense) | none | 6.8 | 4.7 | 19 |
| DeepSeek V4 Flash REAP 150B (fp4 experts as MXFP4, all on the card, the CUDA chain) | none | 10.2-10.3 | 10.3 | 408 |
| DeepSeek V4 Flash (167 GB, streamed) | none | 3.2-3.6 | 2.5-3.3 | |
| DeepSeek V4.1 Flash UD-IQ1_S (233 GB, 99% of the routed experts on the card) | none | 11.8 | 13.5 | 313 |
| GLM-5.3 int4-g64 (744B, 419 GB, streamed) | none | 0.4-0.6 | 0.4-0.5 | |

DFlash2 drafters (`COLI_DFLASH=<dir>`): RadixArk/Qwen4-35B-A3B-Dflash2,
z-lab/Qwen3.8-27B-DFlash2, incoai/Qwen3.8-Flash-Next-DFlash2. They gain most on code;
on prose the MTP head is as fast or faster.

GLM-5.3-Flash runs a decode step as one frame on the CUDA chain: the routing and the
routed experts too where the tier holds every expert of a layer (`COLI_CUDA_CHAIN_MOE`,
the clamped SwiGLU in the kernels), 15.5 -> 16.5 tok/s. Its MTP head (the GGUF's
`blk.45.nextn.*`, its 288 experts 2.4 GiB on the card, counted in the plan) drafts a token
a step in about 4.6 ms; the main model verifies it with the token it picked, two rows for
about 1.25 times the cost of one, and a rejected draft puts the KDA state back as the
first row left it. 58% of the drafts are taken on prose, 92% on code, and the text is the
model's own. Where the head gives its draft a probability of 0.95 or more it drafts a second
from its own draft and output (`GLM53_MTP_P2`), the verify three rows: code 24.3 -> 27.3
tok/s, prose as with one draft.

A GGUF of DeepSeek V4 Flash runs on the engine's CUDA chain, attention included; where
its experts would all fit but for the RAM cache's floor of 32 slots a layer, the plan
lowers that floor (to 8 at least, `UNIFIED_RAM_SLOTS_MIN`) so they do: UD-Q2_K_XL's
11,008 experts (90 GB) went from 10,138 on the card to all of them (the tier also stopped
taking 64 streaming slots from them when every expert fits), 2.6-4.8 -> 12.5-12.9 tok/s.
The routed experts then run in the chain's frame as GLM-5.3-Flash's do (the router as
`coli_v4_route` makes it: sqrt(softplus), the pick bias, `routed_scaling_factor`; the three
hash-routed layers with their picks from the token table, given to the router, and the two
with MXFP4 experts through MXFP4's integer step and f16 tiles: all 43 layers): 17.0-17.5
tok/s, a 10.7K-token prompt 182 -> 87 s, and 60 s with chunks of 2048 rows (the default
where the card shares the host's memory: each expert's weights read once for more rows);
the indexer's scores of a prompt chunk in tiles of 64 heads by 64 columns (the same bits)
took it to 39 s, the hash-routed layers in the frame to 32, the MXFP4 ones to 27.

On a shared-memory card the expert tier no longer hands rows of a GGUF's experts to the
CPU to balance the two (`COLI_VK_TIER_BALANCE=1` does): the CPU's integer kernels for
i-quants run at a few GB/s on the GB10's Arm cores, and MiMo-V2.6-Flash IQ2_XXS went
8.6-9.5 -> 9.9-10.8 tok/s; FP8 and int4 experts keep the balance, which pays there. Its
prompt ran the attention of 192-wide heads on the plain kernel, 110 of 163 s of device time:
prompt chunks now take the tensor cores' kernel at that width, and chunks of 2048 rows (the
default on a unified-memory card) give the tier's GEMMs more rows an expert: an 11.3K-token
prompt 196 -> 79 s.

DeepSeek V4 Flash REAP (a checkpoint, fp4 experts) runs like the GGUF: the plan puts its
experts on the CUDA tier (`DSV4_CUDA=0`) instead of the engine's FP4 tier, which takes them as
MXFP4 blocks, the same values in a GGUF's layout (12.8 MiB an expert instead of 15.0: all 5,676
fit), and the CUDA chain runs every layer, its FP8 matrices as the backend's fp8 tensors and
its routed experts in the frame. It ran its attention on the CPU before: 4.7 -> 10.2-10.3
tok/s, the 10.7K-token prompt 485 -> 26 s, the greedy text the CPU's. The full V4 Flash
(167 GB) streams the experts that do not fit and stays on the FP4 tier: the chain beside it
gained nothing there (`COLI_CUDA_V4_CHAIN=1` turns it on).

DeepSeek V4.1 Flash UD-IQ1_S (233 GB) holds 11,667 of its 15,360 experts on the card (82 GB)
and 99% of the routed ones a token land there. Its decode is the card's: 64.5 ms of device
time a token, the attention's Q6_K and Q5_K matrices read at about 200 GB/s. The memory left
went down to 6 GB during the 10.7K-token prompt. Its DSpark head (`--mtp` at import) was
slower on UD-IQ1_S where it was measured, and is not linked by default.

GLM-5.3 (744B, the catalog's int4-g64 container, 419 GB) runs on a 121 GB Spark from its NVMe:
about 8 GB of experts a token come from the disk (57-86% of the routed experts are in memory),
and the decode is the disk's. The plan sets colibri.c's expert reads to O_DIRECT, piped,
prefetched and queued on io_uring with 32 readers where the GPU shares the host's memory and
the disk is the bottleneck: buffered reads gave 0.6 GB/s and about 20 s a token cold, these
2.2-3.8 GB/s, a 12-token prompt 44 -> 15 s and the decode 0.3 -> 0.4-0.6 tok/s. The GGUF of
the same model (unsloth's UD-IQ1_S, 217 GB) runs on the CUDA chain with experts a third the
size.

The setup's catalog lists the GGUFs measured here beside the official checkpoints (never the
setup's own pick): `deepseek-v4-flash-q2`, `glm-5.3-flash-iq2` and `mimo-v2.6-flash-iq2`.

Qwen-Image-2.1 on the CUDA chain, 8 steps of the Turbo checkpoint or 30 of the base one:
0.66 s a step at 512x512 and 2.83 s at 1024x1024, the VAE 1.8 s and 4.4-5.1 s, the
official checkpoint loaded in 13.6 s.

Qwen3.8-Flash-Next UD-Q6_K_XL does not fit the 121 GB the system shows: the GPU holds
86 GB of its experts, reads the RAM cache's where they are, and the host reads the rest
from the disk (the GB10's NVMe gives 10-12 GB/s to 7 MB reads, 0.7 ms each at depth 1);
the memory available stays at 5-6 GB. Its GGUF carries no MTP head: unsloth ships it
apart (`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`), and `tools/gguf_import.py --mtp` adds it.
