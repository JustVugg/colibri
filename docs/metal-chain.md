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
- **Resident experts**. On macOS 15 or later, when the tier holds all the model's
  experts, the OLMoE, Qwen3.8/4 and Inkling-2 chains can route, run and
  combine compatible GGUF experts on the GPU. The kernel handles SwiGLU
  with or without a clamp and SiTU, including Inkling-2's external scales.
  The CPU reads the selected IDs after the frame finishes.
  On this path OLMoE waits at the end of the decode frame.
  The build needs the macOS 15 SDK or newer. With a partial cache, exact mode
  or host routing enabled, the engine uses its usual per-layer path.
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

## Partially resident experts

The OLMoE, Qwen3.8/4 and Inkling-2 Metal chains enable three optimizations
by default for compatible GGUFs. Set any switch below to `0` to disable that
optimization alone. The router keeps choosing the same number of experts.
Other engines using the shared streaming tier can opt into progressive
prompt scheduling. Their decode loops require separate integration.

* With `COLI_METAL_ADAPTIVE=1`, the CPU cache can borrow idle Metal streaming
  buffers during single-token generation. The buffers share physical memory
  with the CPU. Each view uses the packed sizes of that layer's gate, up and
  down matrices. The engine removes borrowed slots from the lookup index and
  LRU before a multi-row step or a KV cache contraction. The loan adds no
  second copy of the weights. OLMoE skips lending with a pilot or pinned
  hot set. Qwen lends only after the normal cache fills. Inkling-2 requires
  contiguous gate and up rows and preserves any history pins.
* With `COLI_METAL_PROGRESSIVE=1`, the tier submits ready prompt experts
  before filling the next group of up to eight. During generation, if the
  layer cache can hold top-k, the engine pins hits and reads confirmed misses
  concurrently while Metal runs the resident experts. The CPU works on hits
  first and consumes each completed read. Promotion and summation stay in
  router order. OLMoE skips this path with a pilot. Qwen reuses its batch
  reservations and can read gate, up and down separately. A rank becomes
  ready only when all three reads finish. `Q38_EXPERT_PARALLEL_READS=0`
  disables concurrent decode reads. Inkling-2 excludes pinned slots when
  checking the available capacity.
* With `COLI_METAL_DEFER=1`, a Metal kernel combines CPU and GPU results in
  rank order during generation. The next dense readback fences the work.
  That keeps weights and scratch alive while removing a separate host wait
  for the expert batch. The router still needs one readback per layer. The
  ordinary join remains available when the pilot or load balancing needs it.
  Qwen adds its shared expert separately. Inkling-2 applies each device
  expert's external down scale once and keeps the ordinary join when
  top-p trimming removes ranks.

## Reproducing the comparison

Save a copy of the reference Metal executable before rebuilding. From the
repository root, set `GGUF` to the OLMoE-1B-7B-0125-Instruct Q4_K_M file
and run the following commands.

```sh
make -C c METAL=1 olmoe
python3 c/tools/gguf_import.py "$GGUF" model.colibri --mode link
python3 c/tests/bench_metal_experts.py --reference /path/to/original-olmoe \
  --engine c/olmoe --model model.colibri --out results
```

The runner checks available RAM and macOS memory pressure before each
process. It reserves 8 GiB of headroom beyond the estimated test footprint.
It uses one warm-up process and three rounds in rotating order, with prefix
reuse disabled. Each process starts from a fresh tier. `trials.csv` records
time to first token summed across prompts, decode throughput excluding first
tokens, wall time, waits and expert counters. The JSON files contain IDs and
emitted bytes for every greedy token. A mismatch or an inactive feature
fails the comparison. Supply the saved `prompts.json` via `--prompts` if the
repository README has changed.

## Measured

For Qwen4-35B-A3B on the [dedicated decoder](qwen38.md) and Inkling-2-Mini
on the shared chain, see the [M4 Pro comparison](experiments/metal-streamed-2026-12-29/README.md).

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

## Settings

| Variable | Default | |
| --- | --- | --- |
| `COLI_METAL_SPIN_MS` | 2 | how long the host spins on a batch before it sleeps on it |
| `COLI_METAL_XB_FUSED` | on | the tier's GGUF experts on the fused gate/up and down kernels |
| `COLI_VK_CHAIN_MOE` | on where supported | `0` restores CPU routing between layers while the tier can still compute the experts on Metal |
| `COLI_VK_TIER_DECODE` | by the round trip | `1` the tier takes decode and verify steps, `0` the CPU does |
| `COLI_VK_TIER_GEMM_ROWS` | 9 on Metal | the rows from which an expert's product runs on the GPU |
| `QWEN36_METAL_EXACT` | off | the GPU's products in the CPU's order of additions (slower; for checks) |
| `QWEN36_EXPERTS_IN_PLACE` | off | the Qwen3.6 graph reads routed experts in place from the file's pages, not copies in the cache's slots (slower on the VM; not measured on a Mac with its own GPU) |

See [ENVIRONMENT.md](ENVIRONMENT.md) for the full rows.
