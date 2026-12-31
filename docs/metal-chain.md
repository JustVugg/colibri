# The chain engines on Metal

[Qwen3.6 on Metal](qwen36-metal.md) · [Vulkan](vulkan.md) · [Environment](ENVIRONMENT.md)

The engines that run their layers as one chain on a GPU (`vk_chain.h`) run it on
Apple's GPU in a `METAL=1` build: qwen38 (Qwen4, Qwen3.8), inkling (Inkling-2),
olmoe, mimo, colibri (GLM-5.2), glm53 (GLM-5.3), kimi_k3 (Kimi K3 and K3.1),
deepseek_v41, deepseek_v4 and hy4_flash. `c/vk_metal.c` implements the chain's
calls with Metal on the Qwen3.6 graph's runtime (`qwen36_metal.m`), and
`c/metal/chain.metal` holds the kernels the graph did not have. The
routed-expert tier (`vk_tier.c`) is compiled as it is, with its device side in
`c/vk_metal_tier.c`. Its experts sit in Metal buffers that the CPU fills in
place, because the CPU and the GPU share the memory.

## Build and run

```sh
make -C c qwen38 inkling METAL=1                # or any engine above; deepseek-v4 for deepseek_v4
COLI_VULKAN=1 ./c/coli serve --model /path/to/qwen4.colibri   # the chain and its tier on the GPU
```

`make -C c metal-chain-check METAL=1` checks every chain op against the CPU,
and `make -C c tests/test_qwen36_kernels METAL=1` checks the GGUF block kernels.
The builds need OpenMP (`brew install libomp`). Without it the Makefile says so
and the CPU side runs on one thread.

## What runs where

- **Prompt**: the chain runs the dense layers (attention, DeltaNet, the shared
  expert) on the GPU, and the tier runs the routed experts of each prompt chunk
  there. The experts a chunk needs and the tier does not hold are streamed
  through its slots. On Metal the tier keeps at least 320 MiB for this, so a
  large RAM cache (`--cap`) does not push the prompt back to the CPU.
- **Decode and verify** (8 rows or fewer): the tier measures the GPU's round
  trip for an empty batch once, when it starts. Under 200 us (Apple Silicon's own
  GPU), the tier takes decode steps too. Above that (a paravirtual GPU at
  0.4-0.7 ms), the routed experts run on the CPU's grouped path from the RAM
  cache, because waiting for each layer's experts cost more than computing them
  (Qwen4 on the VM: 5.4 tok/s with the tier, 8.5-9.2 without).
  `COLI_VK_TIER_DECODE` sets it.
- **MTP drafts** stay on with the chain on Metal.
- **DeepSeek V4**: its routed experts (MXFP4) run on the tier with V4's own
  activation (bf16 roundings, the route weight, E4M3 in blocks of 128 before
  down). The matrices the host keeps (the router, the compressor's rows for the
  CPU's own steps) stay on the CPU unless `COLI_VK_DENSE=1`.
- **Block types** on the GPU: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4 and
  NVFP4 (Inkling-2's experts); per-row int8, int4, MXFP4 (DeepSeek V4's and Kimi
  K3's experts), FP8 E4M3, bf16, f16 and f32. The kernels decode them with the CPU's exact
  decoders' operations.
- **Expert reads**: a GGUF expert's read bypasses the page cache
  (`F_NOCACHE`, `Q38_DIRECT`). Without that, every expert in the RAM cache was
  also held by the system's file cache.

## Measured

A 16 GB Mac VM ("Apple M5 Pro (Virtual)", 12 vCPU, paravirtual GPU), a
808-token prompt and 128 new tokens, thinking off:

| | prompt | decode |
| --- | ---: | ---: |
| Qwen4-35B-A3B UD-Q4_K_XL (36 GB), CPU engine with MTP | 34 s | 8.3 tok/s |
| the same, chain and tier (the default) | 16 s | 8.8-9.5 tok/s |
| the same, `--cap 75` | 16-17 s | 9.2-10.6 tok/s |
| Inkling-2-Mini UD-Q4_K_XL (17.6 GB), CPU engine | 127 s | 3.0 tok/s |
| the same, chain and tier | 14.4-15.3 s | 3.15-3.4 tok/s |

The model does not fit in RAM, so decode waits on the disk: about 155 of the
250 ms of a Qwen4 forward are expert reads. The RAM plan sizes the expert cache
itself: on macOS, where the expert reads skip the file cache, it keeps half of
the slack it keeps elsewhere, 68 slots a layer on this machine instead of 54.
Back to back there: 56 slots 7.9-8.7 tok/s, 68 slots 9.0-9.8, 75 slots 8.6-10.2
with slower prompts; at 90 slots the system starts to swap.

Bare-metal Apple Mac mini with M5 Pro (18 CPU cores, 20-core Metal 4 GPU, 64 GB
unified memory, macOS 27.3, internal SSD 7.05 GB/s `O_DIRECT`),
**Hy4.1-flash 220B-A12B `Q4_K_M`** (`hy4_flash`, 156.8 GiB linked 2-part GGUF,
`colibri 2.5.0` `db94e336`; full report and raw logs:
[hy4-flash-m5pro-metal-2026-12-29.md](experiments/hy4-flash-m5pro-metal-2026-12-29.md)):

| workload / config | prefill / read | decode / write | peak footprint / free RAM |
| --- | ---: | ---: | ---: |
| 20-tok prompt → 32 tok, CPU (`COLI_VULKAN=0`, `RAM_GB=20`), 3-run median | 2.5 tok/s (7.86 s) | 3.49 tok/s | 27.93 GB peak, 0 added swap |
| the same, **Metal chain + tier** (`COLI_VK_TIER_GB=18`, `RAM_GB=1`, `WARM=0`), alternating 3-run median | **3.0 tok/s (6.69 s)** | **4.81 tok/s** | **23.34 GB peak**, 0 added swap, 32/32 exact |
| `coli speedtest` (`--ctx 8192`, `COLI_VK_TIER_GB=18`, `RAM_GB=1`) · short (72 → 128 tok, 3 runs) | TTFT 10.03 s | **4.54 tok/s** | loaded in 2 s, 12.1 GB min free RAM |
| `coli speedtest` (`--ctx 8192`, `COLI_VK_TIER_GB=18`, `RAM_GB=1`) · 4,050-tok prompt (→ 64 tok, 2 runs) | **20 tok/s** (TTFT 207.1 s) | **4.19 tok/s** | 0 added swap |

On 64 GB unified memory, only 21–23% of the 20,992 routed experts fit in the
18–20 GiB Metal tier alongside the 7–8.5 GB dense chain, so decode remains
SSD-streaming bound. Leave `RAM_GB=1` and set `COLI_VK_TIER_GB=18` explicitly
with `COLI_VK_TIER_WARM=0`: a large `RAM_GB` (e.g. `32`) starves the tier's
auto-budget down to 2 resident experts (`2.97 tok/s`), while raising
`COLI_VK_TIER_GB` to `24–32` triggers swap (`3.59–3.78 tok/s` in `coli serve`,
`1.61 tok/s` at 32 GiB).

## Settings

| Variable | Default | |
| --- | --- | --- |
| `COLI_METAL_SPIN_MS` | 2 | how long the host spins on a batch before it sleeps on it |
| `COLI_METAL_XB_FUSED` | on | the tier's GGUF experts on the fused gate/up and down kernels |
| `COLI_VK_TIER_DECODE` | by the round trip | `1` the tier takes decode and verify steps, `0` the CPU does |
| `COLI_VK_TIER_GEMM_ROWS` | 9 on Metal | the rows from which an expert's product runs on the GPU |
| `QWEN36_METAL_EXACT` | off | the GPU's products in the CPU's order of additions (slower; for checks) |
| `QWEN36_EXPERTS_IN_PLACE` | off | the Qwen3.6 graph reads routed experts in place from the file's pages, not copies in the cache's slots (slower on the VM; not measured on a Mac with its own GPU) |

See [ENVIRONMENT.md](ENVIRONMENT.md) for the full rows.
