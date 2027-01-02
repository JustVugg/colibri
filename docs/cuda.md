# CUDA backend (Linux)

colibrì includes an opt-in CUDA backend for model-resident tensors. Streaming
experts deliberately remain on the original CPU path: copying an expert from
NVMe to the GPU on every use would only replace the disk bottleneck with a PCIe
bottleneck. Resident quantized tensors are uploaded lazily once and reused.

```bash
cd c
make cuda-test CUDA=1                  # q8/q4/q2/f32 kernel correctness
make CUDA=1
# optional dense-path experiment (hot experts are configured below)
COLI_CUDA=1 COLI_GPU=0 CUDA_DENSE=1 SNAP=/nvme/glm52_i4 ./colibri 64 4 4
```

Requirements: Linux, an NVIDIA driver, and a CUDA Toolkit under
`/usr/local/cuda` (override with `CUDA_HOME=/path/to/cuda`).
`CUDA_ARCH=native` builds for the GPU in the current machine. Requesting CUDA
with a CPU-only binary, an invalid device, or an unavailable runtime fails at
startup instead of silently falling back. For Windows, see
[windows.md](windows.md) (runtime DLL path).

## The VRAM expert tier

A measured `PIN` profile promotes its hottest experts into a persistent VRAM
tier while keeping the rest in RAM:

```bash
STATS=stats.txt SNAP=/nvme/glm52_i4 ./colibri 64 4 4   # collect routing frequencies first
COLI_CUDA=1 COLI_GPU=0 CUDA_EXPERT_GB=16 \
PIN=stats.txt PIN_GB=160 SNAP=/nvme/glm52_i4 ./colibri 64 4 4

# multi-GPU expert tier, 150 GB total budget across six 32 GB devices
COLI_CUDA=1 COLI_GPUS=0,1,2,3,4,5 CUDA_EXPERT_GB=150 \
CUDA_DENSE=1 PIN=stats.txt PIN_GB=300 RAM_GB=226 \
SNAP=/nvme/glm52_i4 ./colibri 64 4 4

# large-RAM host: fill safe VRAM, then keep every remaining expert in RAM
COLI_CUDA=1 COLI_GPUS=0,1,2,3,4,5 CUDA_EXPERT_GB=auto \
CUDA_DENSE=1 COLI_CUDA_ATTN=1 PIN=stats.txt PIN_GB=all RAM_GB=auto \
SNAP=/nvme/glm52_i4 ./colibri 64 4 4
```

Selected experts are uploaded during startup, so capacity failures occur before
inference. The budget is clamped against free VRAM after reserving the projected
dense resident set and 2 GB of runtime headroom per device. With `COLI_GPUS`,
`CUDA_EXPERT_GB` is a total budget across the device set; experts are assigned
whole to the least-loaded device that can hold them. Multi-GPU runs default to
`PIN_FILL=1` (measured hot set first, then unused VRAM filled with zero-heat
experts) and `CUDA_RELEASE_HOST=1` (RAM copy released after upload, reloaded
from disk only if CUDA later fails).

`CUDA_EXPERT_GB=auto` fills each device up to measured free memory minus
projected dense tensors and headroom. `PIN_GB=all` then loads the remaining
routed experts into RAM **up to the `--ram` budget** (it clamps — [#229](https://github.com/JustVugg/colibri/issues/229)),
eliminating decode-time disk misses when capacity permits. This mode is intended
for dedicated high-memory inference hosts.

### Full-residency reference result (6× RTX 5090, 251 GiB host)

`CUDA_EXPERT_GB=auto PIN_GB=all` selected a 176.7 GB VRAM tier + 191.3 GB RAM
tier (all 19,456 experts resident), adapting the VRAM tier every 16 tokens.
With the GPU-resident pipeline (`COLI_CUDA_PIPE=2`) and Tensor-Core W4A16
dispatch (`COLI_CUDA_TC_W4A16=1`), 96-token greedy decode measured
**5.8–6.8 tok/s** (TTFT ~13 s; 1571-token prefill ~122 s then 4.2 tok/s).
Full experiment log: [experiments/glm52-6x5090-2026-07-12.md](experiments/glm52-6x5090-2026-07-12.md).
These are host-specific capacity results, not portable defaults.

## Experimental lossless compressed expert tier

An optional [DietGPU](https://github.com/facebookresearch/dietgpu) ANS tier keeps
warm int4 experts compressed in VRAM and decodes the selected tensors directly
to reusable device scratch before grouped expert matmul. It does not quantize,
prune, substitute, or move expert weights over PCIe during decode.

This path is disabled in normal builds. DietGPU must first be built as shared
libraries, then supplied explicitly:

```bash
make CUDA=1 COLI_ANS=1 DIETGPU_ROOT=/opt/dietgpu
```

Create the sidecar once using the same model, hot-expert profile, device set,
and placement budget intended for inference:

```bash
COLI_CUDA=1 COLI_GPUS=0,1,2,3 CUDA_EXPERT_GB=auto \
PIN=stats.txt PIN_GB=all CUDA_RAW_EXPERTS=2500 \
COLI_ANS_SIDECAR=/models/glm52-experts.ans COLI_ANS_PACK=1 \
SNAP=/models/glm52-int4 ./colibri 1 4 4
```

Remove `COLI_ANS_PACK` to load the sidecar. Records are checked against the
expected format, dimensions, raw size, codec bound, and file length. A sidecar
is tied to its exact expert placement order; changing the model, profile,
budgets, raw-prefix size, or device set requires repacking it.
On Linux, `COLI_ANS_DIRECT=1` uses aligned direct reads while retaining the same
sidecar format. `COLI_ANS_PROFILE=1` prints a one-line load-time breakdown.

On a 6× RTX 5090 host with GLM-5.2 int4, a 2,500-expert raw tier plus 8,128
compressed experts increased VRAM capacity from 9,335 to 10,628 experts
(+13.9%). The original controlled runs measured 6.19→7.12 tok/s over 32 tokens
(+15.0%), and 6.75→7.31 tok/s over 128 tokens (+8.3%). A later fixed-token
revalidation on current `dev` measured a smaller 8.17→8.54 tok/s median gain
(+4.5%) against the full 176.6 GB raw tier. Pinned asynchronous staging reduced
placement from 197 to 157 seconds; aligned direct reads reduced it further to
80–103 seconds across two runs, with the 110 GB archive read accounting for
18.94–19.23 seconds.

The archive itself is lossless: every decoded weight byte is verified against
the original tensor and incompressible records are rejected. That does **not**
guarantee identical generated text versus the raw-tier placement. Moving more
experts from CPU execution into CUDA changes floating-point accumulation order;
a current greedy A/B diverged after a near tie even though both weight paths
were byte-exact. Treat output identity as a measured workload result, not a
property of the compression format. The archived DietGPU dependency therefore
remains an experimental build-time option. Live `REPIN` is disabled because it
would invalidate the sidecar's fixed expert order.

## The GPU-resident pipeline (`COLI_CUDA_PIPE`)

`COLI_CUDA_PIPE=2` keeps the residual stream on-device across layers: rmsnorms,
residual adds, router GEMMs and the shared expert run on the GPU while the CPU
expert loop runs uninterrupted, with batched attention and grouped expert
uploads at prefill. On a single-GPU host this also pays at decode (S=1):
**+49%** measured on a 5070 Ti ([#273](https://github.com/JustVugg/colibri/issues/273)/#274);
on multi-GPU hosts the per-layer P2P hops cancel the gain, so the decode gate is
device-count aware. `COLI_CUDA_TC_W4A16=1` enables Tensor-Core int4×fp16 mixed
dispatch for batched rows (pays at ≥16 rows).

qwen36 has its own form of this, shaped like the Vulkan chain: `COLI_CUDA_CHAIN=1`
runs every layer as one chain on the card (`c/cuda_chain.h`, `c/qwen36_cuda_chain.h`;
docs/qwen36-cuda-tier.md, "The dense chain on the card").

## The engines' routed-expert tier on CUDA (`cu_tier`)

The routed-expert tier the Vulkan engines share (`c/vk_tier.c`, [vulkan.md](vulkan.md#the-routed-expert-tier-vk_tierc)) also runs on a CUDA device: `c/cu_tier.c` compiles the same file again over a CUDA backend (`c/cu_xb.cu`, through the table in `c/cu_tier_ops.h`), so the history, the warm start, the promotions, the host pool and the hybrid steps are the Vulkan tier's, and its lines read `[CUDA] tier <engine>`. It takes the same `COLI_VK_TIER*` settings.

- **Formats:** colibri's (int8 a row or per group, int4 pairs, int3-g64, MXFP4, FP8, bf16, f32) and a GGUF's block types as the file has them, through the same block decoders as `cuda_bd.cuh`'s GEMVs, in the CPU's integer form (`GQ_EXACT=1`: the float form).
- **The host pool:** the experts the card leaves sit in mapped page-locked RAM that the card reads over the bus; the CPU computes a small step's pairs from it in place (the hybrid, `COLI_VK_HYBRID=0` off).
- **Streaming a prompt's cold experts** (`COLI_CUDA_TIER_STREAM`): an expert a prompt step gives at least the rows its upload is worth goes to a streaming slot (a host pool expert copied there on the card) and runs on the dense matrices' f16 tiles (`coli_cuda_bd_gemm_raw`), in sub-batches on two halves with their own streams, each waiting for the other's slot copies. DeepSeek V4.1-Flash UD-IQ1_S on an RTX PRO 4000, a 4104-token prompt: 333 -> 21 GB of experts read from the disk, 5.75 -> 7.42-7.57 tok/s.
- **A second device** (`COLI_VK_DEV2`, [vulkan.md](vulkan.md#a-second-device-coli_vk_dev2)): the experts after the primary card's on another CUDA card, as on Vulkan. `COLI_VK_DEV2=auto` takes the first CUDA device that is not the primary, `COLI_VK_DEV2=<index>` that CUDA device (the primary's own index: a second logical device on the same card, the test mode). It has its own memory (the tier's pool 3, `COLI_VK_RESERVE2_GB` left free), its own block decoder table, scratch, streams and events; every step sends it the batch of its own residents beside the primary's, on the GEMV route; its uploads go on its own copy stream, and a tensor freed while either card has a batch in flight waits for both. A batch that fails (`COLI_VK_DEV2_FAULT=n` fails the n-th, for tests) stops it: its experts go back to the CPU and the tier goes on with the primary card. `tests/cuda_tier_engines.sh` runs glm53 (decode, evict, fault) and DeepSeek V4.1 (decode, fault) with the same card twice against the CPU. Not measured: speed on two real cards (the machines here have one).
- **Not on CUDA yet:** the dense chain's expert table and the low-bit formats (fmt 200-203). Only Qwen3.8's low-bit sidecars use those, and Qwen3.8's own CUDA tier takes FP8 experts and a whole int4-g64 sidecar (fmt 4, the experts the card leaves on the CPU): a build with Vulkan too hands the sidecars' experts to the Vulkan tier and its host pool on the same card ([qwen38.md](qwen38.md#routed-experts-as-int4-g64)).
- **GLM-5.3 Flash, DeepSeek V4.1 and MiMo** (`COLI_CUDA=1`, no Vulkan tier): the CUDA device opens for the routed experts, as their checkpoint or a GGUF holds them. Their dense matrices go to the same card where they fit (below, `cu_dense.h`): GLM-5.3's resident ones, a DeepSeek V4.1 GGUF's, and MiMo's in f32, int8 or a GGUF's blocks (its bf16 and FP8 stay on the CPU); a DeepSeek V4.1 GGUF's prompt runs its layers on the CUDA chain (below). A build with Vulkan too runs these engines on Vulkan unless `COLI_VULKAN=0`, since Vulkan's dense chain runs a layer's work on the card in one frame. `tests/cuda_tier_engines.sh` runs each of these engines and Kimi K3 on its tiny fixture against its CPU run on a CUDA card (the tokens, DeepSeek V4.1's oracle, Kimi K3's logits).
- **Kimi K3** (`COLI_CUDA=1`, `K3_CUDA=1`, no Vulkan tier): the routed experts, a checkpoint's MXFP4 or a GGUF's blocks, resident in the tier from the history, with SiTU on the card. The per-call path that uploaded every routed MXFP4 expert at every decode step stays off once the tier is on; the experts it has not taken run on the CPU. Its dense matrices go to the card where they fit (below), which UD-IQ1_S's 41.6 GiB does not on a 24 GB card. unsloth's UD-IQ1_S (594 GB) on an RTX PRO 4000 (24 GB) with 62 GB of RAM, a 181-token prompt and 128 tokens: 0.6 tok/s of prompt and 0.26 of decode, against 0.4-0.5 and 0.18-0.22 on the CPU and 1.0 and 0.28 on Vulkan, whose chain also puts 45 of the 93 layers on the card; most experts come from the disk, which sets the pace.
- **DeepSeek V4** (`make deepseek-v4 CUDA=1`, `COLI_CUDA=1` with no Vulkan tier) uses it for a GGUF's experts, and puts the GGUF's dense matrices on the same card (below).

### The dense matrices on the card, a matrix at a time (`cu_dense.h`)

The tier leaves an engine's dense part on the CPU, which reads all of it every token. `cu_dense.h` puts it on the tier's card: each matrix goes up the first time it is used, in the backend's formats (f32, int8 rows, int4 in groups, a GGUF's blocks, rows the CPU holds interleaved by 16 back to the file's), its handle in the engine's matrix struct, and runs there from then on (the GEMV for a decode step, the tensor cores' tiles for a prompt chunk). DeepSeek V4 and V4.1 (a GGUF), Kimi K3, GLM-5.3 and MiMo take it; `COLI_CUDA_DENSE=0` keeps the dense part on the CPU.

- **The budget:** the whole dense part where it fits in half of the card's free memory less `COLI_VK_TIER_RESERVE_GB`, else none, and the tier leaves it that room. Kimi K3 UD-IQ1_S with its first 16.7 of 41.6 GiB on the card (`COLI_CUDA_DENSE_GB`) left the tier 865 experts instead of 3463; the card's share of the routed experts fell from 36% to 16.5%, more of them came from the disk, and a request had not finished in the time it took with the dense part on the CPU.
- **The rules** are the Vulkan per-matrix path's: the engine thread, outside OpenMP regions, and only matrices the engine keeps. DeepSeek V4 and V4.1 find a GGUF view by its address (`cud_entry`): V4 in its resident layers, V4.1 for `wo_a`'s groups, a view made for each call; a routed expert's slot, which holds one expert and then another, never takes this path.
- `GQ_EXACT=1` runs a GGUF's blocks in the float form on the card too (`backend_cuda.cu`), as the CPU does.

### DeepSeek V4 with a GGUF on CUDA

The FP4 checkpoint's own CUDA path mirrors native FP4 experts and FP8 and bf16 matrices only, so under it a GGUF's experts and its dense part stayed on the CPU. With `COLI_CUDA=1` the tier above takes the experts, and the dense matrices the engine keeps resident (attention, the compressors and the indexer, the shared expert, the head) go to the same card as the file's blocks: `cuda_bd.cuh`'s GEMV for a decode step, the tensor cores' tiles for a prompt chunk's rows. The engine reads its layers at start, so that the tier's budget leaves them their room, and each matrix goes up the first time it is used. `COLI_CUDA_DENSE=0` keeps them on the CPU.

DeepSeek V4 Flash UD-IQ1_S (82.5 GB) on an RTX PRO 4000 (24 GB, PCIe 4.0 x8) with 62 GB of RAM and an i5-13500, a 120-word prompt (163 tokens) and 128 tokens, a warm-up and four runs, each server on a copy of one expert history:

| | prompt | decode |
|---|---|---|
| CUDA, the experts on the CPU (the tier off) | 7.8-8.4 tok/s | 2.67-2.68 tok/s |
| CUDA, the tier, the dense part on the CPU (`COLI_CUDA_DENSE=0`) | 14.0-14.1 tok/s | 4.11-4.19 tok/s |
| CUDA, the tier and the dense part on the card | 17.4-18.8 tok/s | 7.23-7.70 tok/s |
| CUDA, and the batched attention on the card (the default now) | 23.2-24.4 tok/s | 7.79-8.14 tok/s |
| Vulkan (the tier and the dense chain) | 20-22 tok/s | 6.6-6.9 tok/s |

- The CPU read the dense part (791 matrices, 5.98 GiB) every token: half of a decode step went to it.
- On the card it leaves the tier 2333 experts instead of 3280, and the host pool 614 (4.25 GiB) instead of 7709: the pool takes what RAM has free less the room of the engine's expert cache, and the CPU computes the other experts from that cache (78.5% of the routed experts on the card, 95.6% before).
- A pool that takes the cache's room instead (the cache down to its least, 22 slots a layer: 6215 experts in the pool, 509 disk reads against 4612) measured the same decode (7.60-7.69) and a slower prompt (15.1-15.4), so the cache keeps its room.
- The batched attention (`COLI_CUDA_ATTN_BATCH`): the attention core, the indexer, the KV ring and the mHC mixes on the card. It used to find its device through a layer's FP8 `wq_a` mirror, which a GGUF never has, and stayed on the CPU (about 2.6 s of an 8.3 s prompt); a layer without that mirror takes the device the engine opened, and with the dense part on the card it is on unless `COLI_CUDA_ATTN_BATCH=0`. Two pairs of servers alternated: prompt 23.2-24.4 tok/s against 18.2-18.9 without it, decode 7.79-8.14 against 7.56-7.70.
- In the float forms (`GQ_EXACT=1 COLI_CUDA_BD_FLOAT=1 COLI_CUDA_BD_TILES=0`, and `COLI_VK_TIER_WARM=0`: the warm start places experts from many threads, so its pool can leave out a different few each run) and `COLI_CUDA_ATTN_BATCH=0`, the 40-token greedy text is the CPU's. The batched attention sums in another order than the CPU's, and its text parts from the CPU's within those 40 tokens; take `COLI_CUDA_ATTN_BATCH=0` for a comparison with the CPU.

The same models on the CPU, Vulkan and CUDA, one machine and one build: [gpu-parity.md](gpu-parity.md).

### DeepSeek V4 with a GGUF on CUDA: every layer on the CUDA chain (`deepseek_v4_cuchain.h`)

With the dense matrices on the card the CPU still ran everything between them, a host round trip a matrix: the hyper-connections, the compressors, the indexer, the sparse attention. On DeepSeek V4 Flash UD-IQ1_S that was 49 of a decode step's 170 ms (`DSV4_DECODE_PROF`). A forward of a prompt chunk or of a decode step now runs every layer on the card, the Vulkan chain's layout (`deepseek_v4_chain.h`) op for op on `cuda_chain.cu`'s ops and their DeepSeek twins (`cuda_dsv4c.cuh`):

- **A layer:** frame A1 (the FFN branch of the layer before written back, the attention site's split, collapse and norm, the attention with the compressor, the indexer's keys, queries, scores and top-k on a ratio-4 layer, the sparse attention with the sink, `wo_a` by its output groups and `wo_b`, the FFN site's split, collapse and norm, its rows down to the host), the host's routed experts (`coli_v4_moe_routed`: the router, the tier's batch and the CPU's share) while frame A2 runs the shared expert.
- **The roundings:** V4 rounds to bf16 after nearly every step and an fp8 matrix's input to E4M3 per 128, the indexer's keys and queries through the Hadamard transform to E2M1: the chain rounds where the CPU does (`cc_ds_round`, `cc_ds_swiglu`, bit for bit against the engine's C in `tests/test_cuda_dsv4c.cu`). A 908-token prompt and 48 tokens gave the same greedy text as the CPU's path with every matrix on the card.
- **The matrices:** `cu_dense.h`'s copies, the per-call path's own (`cud_tensor`); the loader's bf16 and f32 rows (unsloth's compressor and indexer matrices, the mHC mixes) as their ggml types. The block matrices and the head go up in one allocation before the tier sizes itself (`v4u_preload`, `cu_dense.h`'s arena): uploaded at their first use, after the tier had filled the card, they took about 1 GiB more than their bytes (898 allocations' rounding) and the head (UD-IQ1_S's Q4_K, 298 MB) found no room, the CPU reading it every token.
- **The state:** the window ring, the compressed rows, the compressors' rings, the indexer's keys and ring go up as far as the card does not hold them and come back as the CPU would leave them; every host write lowers the card's watermarks. The compressed rows are planned at the served context up to 16384 positions (the tier leaves them and a chunk's scratch: 524 MiB at V4 Flash's), past it they grow with the conversation.
- **Not here:** a forward past the attention's 3072 entries, a model whose matrices the card does not hold, `KV_SLOTS` above 1: the CPU runs those layers between the card's matrices, as before. `COLI_CUDA_V4_CHAIN=0`: never. `COLI_CUDA_V4_ROWS`: a prompt chunk's rows (256).

The README's protocol on an RTX PRO 4000 (PCIe 4.0 x8), an i5-13500 and 62 GB of RAM, `coli serve` with `COLI_CUDA=1` (the tier's recipe `coli` sets for V4 Flash there: the engine's cache at its least, the partial promotions and the hybrid split), a 1000-token prompt and 300 tokens, four answers a serve, two serves a side alternated in each table:

| | the CPU between the matrices | the CUDA chain, the head on the CPU |
|---|---|---|
| prompt, the first answer | 20.3-21.0 tok/s | 32.6-32.7 tok/s |
| prompt, the later ones | 27.4-28.0 tok/s | 54.6-59.2 tok/s |
| decode, the first answer | 5.08-5.15 tok/s | 7.16-7.23 tok/s |
| decode, the fourth | 7.04-7.05 tok/s | 9.35-9.89 tok/s |

| | the chain, the head on the CPU | the chain, the head and the matrices in one block |
|---|---|---|
| prompt, the first answer | 31.0-31.3 tok/s | 32.8-33.1 tok/s |
| prompt, the later ones | 54.3-59.2 tok/s | 52.9-58.9 tok/s |
| decode, the first answer | 7.10-7.22 tok/s | 7.53-7.60 tok/s |
| decode, the fourth | 8.99-10.01 tok/s | 11.13-11.32 tok/s |

The chain's room leaves the tier 2305 experts instead of 2392 (15.19 against 15.75 GiB), the head on the card.

### DeepSeek V4 with a checkpoint on the CUDA chain

The same chain takes DeepSeek V4's own checkpoint (FP8 matrices with a scale per 128 x 128 block, FP4 routed experts) where the CUDA tier holds its experts (`DSV4_CUDA=0 COLI_CUDA=1`, the plan's default on a card that shares the host's memory when every routed expert fits):

- **The matrices:** the chain's own copies, FP8 as the backend's fmt=8 tensors with the loader's block scales (the numbers the CPU's kernel multiplies; a decode step's rows on its GEMV, a prompt chunk's as f16 rows on the tiles a GGUF block matrix takes, `COLI_CUDA_F8_TILES`), bf16 as f32 rows.
- **The routed experts:** the tier takes the checkpoint's FP4 as ggml MXFP4 blocks (`COLI_V4_TIER_MXFP4`): an E2M1 code and a UE8M0 scale per 32 weights either way, the codes moved to the GGUF's places. 12.8 MiB an expert instead of 15.0, and a form the frame's MoE runs (`cc_moe`), so no layer waits for the host.
- **The engine's FP4 tier** (`DSV4_CUDA` on, its experts' own mirrors) adds the shared expert in its fused call; under a chain, which adds its own, the routed experts go through its group call alone and come back unrounded, as the CPU's MoE returns them there. The chain runs beside it only with `COLI_CUDA_V4_CHAIN=1`, for decode steps (its prompt keeps the engine's expert bank).

DeepSeek V4 Flash REAP on a GB10, all 5,676 experts on the card: decode 4.7 -> 10.2-10.3 tok/s, a 10.7K-token prompt 485 -> 26 s; six greedy tokens of a story with the same picks as the CPU alone, the largest logit difference 3.8-6.7 (the FP4 tier's own path: 2.7-5.5). Beside the FP4 tier: 4.7 -> 7.0 tok/s. The full V4 Flash (167 GB) streamed: no gain beside the FP4 tier, and the CUDA tier holds too few of its experts.

### DeepSeek V4.1 with a GGUF on CUDA: a prompt on the CUDA chain (`deepseek_v41_cuchain.h`)

On the CUDA tier the CPU ran a prompt's layers: the sparse attention, the hyper-connections and the router were three fifths of a 4104-token prompt of V4.1-Flash UD-IQ1_S (526 s on an RTX PRO 4000). A prompt of more than one chunk (`COLI_CUDA_V41_ROWS`, 256 rows) now runs on the card layer by layer, as the Vulkan chain's `v41c_prompt_lw`, with `cuda_chain.cu`'s ops and their DeepSeek twins (`cuda_dsv4c.cuh`):

- **A layer:** its chunks in order through the mHC split and collapse, the attention (the window ring, the compressor and its latents, the indexer's selection, the sparse attention in three passes, `wo_a` as its output groups' GEMMs, `wo_b`), the write back, the FFN's split and the shared expert; then the layer's routed experts for all its rows in one step of the tier (its streaming), then each chunk's FFN sum. Every row's streams, its attention list (the selection its last index source made) and the candidate source's mask stay on the card from one layer to the next.
- **The matrices:** `cu_dense.h`'s copies (`cud_tensor`, the decode's own), a GGUF's F32, F16 and BF16 tensors as f32 rows (the compressor's and the indexer's in unsloth's files), the mixers' matrices in f32.
- **The state:** each layer's window ring, the compressed rows and index keys and the compressor's group go up as far as the card does not hold them, and come back as the CPU would leave them, so the decode, which stays on the CPU and the tier, and the next prompt read the same state.
- **The memory:** at most `COLI_CUDA_V41_SEG` rows (4096) through the layers at once, a longer prompt in segments of whole chunks, so the chain's memory is bounded by the context (`--ctx`); the tier leaves it (`v41u_plan_bytes`, 0.96 GiB at 8192 positions).
- **Not here:** a decode step, a speculative verify, DSpark's targets, a model whose matrices the card does not hold: the CPU runs those layers; `KV_SLOTS` above 1 (the chain keeps one conversation's state on the card), as on Vulkan. `COLI_CUDA_CHAIN=0`: never.

unsloth's UD-IQ1_S, thinking off, an RTX PRO 4000 (PCIe 4.0 x8), an i5-13500 and 64 GB of RAM, two serves a side alternated:

| | the CPU's layers | the CUDA chain | Vulkan |
|---|---|---|---|
| 4104-token prompt | 7.42-7.57 tok/s | 91.3-97.0 tok/s | 64.3-66.0 tok/s |
| 523-token prompt | 23.2 tok/s | 58.3-59.8 tok/s | 20.6-21.1 tok/s |
| decode | 5.97-6.03 tok/s | 5.65-5.98 tok/s | 5.92-5.96 tok/s |

The chain's room leaves the tier 1930 experts instead of 2116 (15.11 against 16.52 GiB), which the decode, a CPU and tier step, may pay: its range starts lower. The decode reads most of the experts the card does not hold from the disk (the host pool takes the RAM the CPU's cache would have, six slots a layer), and its pace follows the disk.

### GLM-5.3 on CUDA: every layer on the CUDA chain (`glm53_cuchain.h`)

On the CUDA tier the CPU ran GLM-5.3's layers and `cu_dense.h` multiplied each dense matrix on the card a call at a time: about 530 synchronous calls a decoded token of GLM-5.3-Flash, the attention, the hyper-connections and the router on the CPU. With the routed experts on the CUDA tier, every layer now runs on the card, a prompt chunk and a decode step alike, the Vulkan chain's layout (`glm53_chain.h`) on `cuda_chain.cu`'s ops and GLM-5.3's (`cuda_glm53c.cuh`):

- **A layer:** mHC's mix, split and collapse, the input norm, then the KDA layer (its projections, the short convolution with its window, the delta rule with its state, the output norm and gate) or the MLA layer (the query and kv latents with their norms into the latent cache, the k-pooled indexer's keys, pool gates, pooled keys and every row's pools, the absorbed query, the attention core over the selection, the values), the write back; the FFN site's split and norm, then the host's routed experts (the tier's batch and the CPU's share) while the card computes the shared expert, and the sum written back. The final streams come back for the head.
- **The matrices:** `cu_dense.h`'s copies (`Mat.cu`, the CPU path's own), any format it holds (f32, int8 rows, int4 groups, a GGUF's blocks); the MLA's per-head `k_b` and `v_b` as floats; the mixers in f32.
- **The state:** the KDA states and windows stay on the card while the chain runs and come back to the host before anything reads them there (a pin, a state capture, a CPU forward, another conversation); the host's MLA caches stay canonical and the card mirrors them. A device lost while it held the newest state: the state is rebuilt on the CPU from the input rows since the host's copy was current, and the CPU runs from there.
- **The memory:** the tier leaves the chain its room (`g53u_plan_bytes`: the per-head floats, the mixers, the states, the MLA caches at `GLM53_MAXT` positions and a chunk's scratch at `COLI_CUDA_G53_ROWS` rows).
- **Not here:** a layer range, a model the CUDA tier does not take (resident experts open no CUDA device), a matrix with no CUDA form: the CPU runs the layers. `COLI_CUDA_CHAIN=0`: never.

A prompt chunk's matmuls run on the tensor cores (f16 or TF32 tiles): against the CPU a 4-bit trunk's logits move by 3e-4 of the largest, 6e-7 with `COLI_CUDA_TC_GEMM=0`. `tests/cuda_tier_engines.sh` holds the chain to the CPU's tokens and its logits.

unsloth's GLM-5.3-Flash UD-IQ2_XXS (95 GB), an RTX PRO 4000 (24 GB, PCIe 4.0 x8), an i5-13500 and 62 GB of RAM, tokens a second with the thinking counted, two serves a side alternated:

| | the CPU's layers | the CUDA chain | Vulkan (its chain) |
|---|---|---|---|
| a story, first turn (128 tokens) | 2.93-2.95 | 3.57-3.65 | 3.44 |
| the same, second turn | 3.85-4.11 | 4.50-4.68 | 4.38 |
| 523-token prompt | 5.92-6.57 | 10.92-15.16 | 10.30 |
| its 16 tokens of decode | 2.57-2.75 | 3.83-3.98 | 3.64 |

The chain's room leaves the tier 1987 experts instead of 2209 (15.08 against 16.71 GiB). The decode is the CPU's: the experts neither the card nor the host pool holds come from the disk, and the host pool's pairs run on the CPU.

### GLM-5.2 and GLM-5.3 on CUDA: every layer on the CUDA chain (`colibri_cuchain.h`)

A GGUF of GLM-5.2 or GLM-5.3 (the colibri engine, llama.cpp's glm-dsa) under `COLI_CUDA=1` put its routed experts on the CUDA tier and left the attention to the CPU, and its dense matrices too where cu_dense.h's rule (half of the card's free memory) did not hold them: GLM-5.3 UD-IQ1_S's 13.04 GiB stayed on the CPU, which read all of them every token. Every layer now runs on the card, a prompt chunk and a decode step alike, the Vulkan chain's layout (`glm_chain.h`) on `cuda_chain.cu`'s ops and the MLA ops GLM-5.3 Flash's chain added (`cuda_glm53c.cuh`):

- **A layer:** the routed sum of the layer before and its shared expert into the residual, the input norm, the MLA attention (q's latent and its norm, q_b, RoPE on each head's rotated part; the kv latent and its norm into the latent cache, the rotated key into the rope cache; on a full indexer layer the index keys with their LayerNorm and RoPE into their cache and, past `index_topk` positions, every row's top-k, which the shared layers after it reuse; the absorbed query from `k_b`, the core over the cache or the selection, the values from `v_b`, `o_proj`), the residual and the post-attention norm; a dense layer's MLP, or the host's routed experts (the tier's batch and the CPU's share) while the card computes the shared expert. The final rows come back for the norm and the head.
- **The selection:** `cc_dsa_select`, colibri.c's: each row's score of every visible key (per head the dot scaled by 1/sqrt(dim), its ReLU times the head's weight, summed, scaled by 1/sqrt(heads)), the k-th largest found bit by bit, the positions above it and then those equal to it, each in position order.
- **The matrices:** `cu_dense.h`'s copies (the QT's handle, the per-matrix path's own), a GGUF's blocks as the file has them, its F32, F16 and BF16 tensors as f32 rows, colibri's int8 rows and int4 groups (a GGUF's F32 indexer head weights as the dense bits leave them); `k_b` and `v_b` as the file's Q8_0 rows (`cc_mla_hgemv_q8`, the float kernel's bits from a quarter of the bytes), floats in another type. The embedding, read a row at a time, is no part of the dense ask. Every dense matrix goes to the card when it fits beside the chain's own bytes (`cud_open_whole`), as the Vulkan chain's fit takes a discrete GPU's, and the routed experts keep the rest; else cu_dense.h's rule, and the chain stays off.
- **The state:** the host's KV cache (latent, rope key, index keys) stays canonical, every step copies its new rows back, and the card mirrors the bound conversation's behind a watermark that every host write lowers (the CPU's attention, a new KV allocation, a slot adopting rows, a parked prefix restored, another conversation bound). MLA has no recurrent state: a device lost mid-forward leaves nothing to rebuild, and the CPU runs that forward again and from there.
- **The memory:** the tier leaves the chain its room (`glmu_plan_bytes`: `k_b` and `v_b`, the KV mirror at `CTX` positions, a chunk's scratch at `COLI_CUDA_GLM_ROWS` rows). The chain sets itself up at startup, after the tier took its room.
- **Not here:** a layer range, KV_SLOTS' batch of several conversations, a coded KV cache, PILOT and LOOKA, Mistral-Large-4, a matrix with no CUDA form: the CPU runs the attention. `COLI_CUDA_CHAIN=0`: never.

A CUDA build also runs a GGUF's dense matrices through `cud_mm` where the chain does not (the head among them): before, only a build with Vulkan too did, and a CUDA build kept them on the CPU while the tier left their budget free.

A prompt chunk's matmuls run on the tensor cores; `COLI_CUDA_TC_GEMM=0` keeps them exact. `tests/cuda_tier_engines.sh` holds the chain to the CPU's tokens and its logits on a tiny glm-dsa GGUF (decode, prompts in chunks, the DSA selection at top-4 and forced), and `make CUDA=1 cuda-glm53c-check` the selection to colibri.c's position for position.

unsloth's GLM-5.3 UD-IQ1_S (217 GB), an RTX PRO 4000 (24 GB, PCIe 4.0 x8), an i5-13500 and 62 GB of RAM, `coli serve --ctx 8192`, tokens a second with the thinking counted, two serves a side alternated (the CUDA chain and Vulkan in one session, CUDA's CPU layers in the one before):

| | the CPU's attention (dev) | the CUDA chain | Vulkan (its chain) |
|---|---|---|---|
| a story, first turn (128 tokens) | 0.677 / 0.661 | 0.786 / 0.773 | 0.765 / 0.782 |
| the same, second turn | 0.757 / 0.759 | 0.984 / 0.877 | 0.902 / 0.845 |
| 528-token prompt | 2.23 / 2.24 | 4.51 / 4.40 | 4.29 / 3.68 |
| its 16 tokens of decode | 0.612 / 0.610 | 0.727 / 0.723 | 0.728 / 0.823 |

The card holds the 12.5 GiB of dense matrices and the chain's 3.1 GiB, and the tier 581 experts instead of 2190 (Vulkan's chain leaves it 580). A decode profile (`PROF=1`, 64 tokens): the attention 29.2 s on the CPU, 3.3 s with the chain; the rest is the routed experts the card does not hold, from the disk and on the CPU.

### MiMo-V2.6 on CUDA: every layer on the CUDA chain (`mimo_cuchain.h`)

On the CUDA tier the CPU ran MiMo's attention and `cu_dense.h` multiplied each dense matrix on the card a call at a time, a prompt in blocks of 64 rows. With the routed experts on the CUDA tier, every layer now runs on the card, a prompt chunk and a decode step alike, the Vulkan chain's layout (`mimo_chain.h`) on `cuda_chain.cu`'s ops:

- **A layer:** the routed sum of the layer before joins the residual, the input norm, the fused qkv, partial RoPE (the CPU's own angles), the value scale, the new K/V rows into the card's mirrors, the attention with the layer's sliding window and sink logits (`cc_attn_w`; a decode row reads a windowed layer's ring in place, `cc_attn_wr`), o_proj, the residual add and the post-attention norm; layer 0's dense MLP. Then the host's routed experts (the tier's batch and the CPU's share). The head on the last row.
- **The mirrors:** the host's caches stay canonical and each step's rows reach them when its last frame is done, so a lost device loses nothing and the CPU runs on from where they end. The card mirrors them head-major, the values as wide as the keys (MiMo's are 128 wide, its keys 192): a value row's last 64 floats are never written and only reach the outputs the chain drops before o_proj, so the existing attention kernels take them. A full layer's mirror holds `COLI_CUDA_KV_ROWS` positions (16384), planned once: past them a step takes the per-matrix path.
- **The matrices:** `cu_dense.h`'s copies (`DW.cu`), a GGUF's blocks, int8 rows or f32; the release's FP8 and BF16 have no CUDA form (`MIMO_DENSE_BITS=8` makes them int8). With the chain on they go up at start and their host copies are dropped, as the Vulkan chain's `COLI_VK_DENSE_HOST` does, which leaves the tier's host pool that RAM; the CPU reads one back from the checkpoint if it needs it after all (`COLI_CUDA_DENSE_HOST=1` keeps them).
- **A prompt** runs in blocks of `COLI_CUDA_CHAIN_ROWS` (512) rather than `MIMO_CHUNK`'s 64, so its MoE steps are big enough for the tier to stream cold experts to the card.
- **Not here:** a dense part that does not fit `cu_dense.h`'s budget whole, a matrix with no CUDA form, `KV_SLOTS` > 1, `MIMO_TRACE`: the per-matrix path. `COLI_CUDA_CHAIN=0`: never.

`make CUDA=1 mimo-cuda-chain-check` holds the chain to the CPU's tokens (and the CPU's f32 tokens to Xiaomi's oracle) on the tiny fixture: an f32 and an int8 trunk, the prompt in one chunk, in chunks of 3 rows, in the engine's blocks of 3 and of 1, mirrors of 12 positions with the per-matrix path past them, and there a card whose matmuls fail (`COLI_GPU_FAIL_AFTER=0`: the matrices read back).

ggml-org's MiMo-V2.6-Flash-MOPD Q2_K_S (106 GB) at the default 131072-position context, an RTX PRO 4000 (24 GB, PCIe 4.0 x8), an i5-13500 and 62 GB of RAM, `coli serve`, four 64-token answers three times over (two serves a side, alternated) and a 2832-token document:

| | per-matrix path (before) | the CUDA chain (now) | Vulkan (its chain) |
|---|---|---|---|
| first round | 3.50-4.85 tok/s | 3.59-4.90 | 3.04-3.93 |
| second round | 4.85-6.03 | 4.91-6.88 | 4.25-5.17 |
| third round | 5.19-6.14 | 5.43-8.71 | |
| the four answers, third round, summed | 22.6, 22.8 | 29.7, 26.8 | |
| 2832-token prompt | 296.5 s (10 tok/s) | 86.9 s (33 tok/s) | 123.9 s (23 tok/s) |

The same document gives the same answer on every path. A decode token is the experts' on this machine, about 95% of it: those the card holds, the host pool's computed by the CPU, and the rest from the disk. So the chain gives the decode little by itself; the decode's gain is the tier's: the dense matrices' host copies dropped give its host pool 42.0 GiB of RAM instead of 37.2, and its partial promotions, on for MiMo (`COLI_VK_TIER_PROMOTE_PARTIAL=4`; `0` keeps them off), move up to 4 experts a forward that the card read from the host pool or the CPU computed onto the card, so the third round is the fastest. Mirrors for the whole context (7 GB) had left the tier 1184 experts instead of 1937 and the decode a tenth slower: hence `COLI_CUDA_KV_ROWS`.

### Hy4-Flash on CUDA: every layer on the CUDA chain (`hy4_cuchain.h`)

With `COLI_CUDA=1` Hy4-Flash's trunk, its attention (`coli_cuda_hy4_attention`) and its routed experts' tier were on the card, but every matrix was a call of its own with a host round trip (the rows up, the kernel, the rows down, a wait), and the iHC mixes, the norms, the Engram gate and the indexer's pooling ran on the CPU between them: about fifteen trips a layer, 40 of a decode token's 94 ms on an RTX PRO 4000. Now a layer is one frame on the CUDA chain (`cuda_chain.cu`'s ops and Hy4's own, `cuda_hy4c.cuh`), the streams staying on the card from layer to layer:

- **A frame:** the FFN of the MoE layer before joins the streams (the routed sum the host sent, the latent up projection, the shared expert, the sandwich norm, the iHC write back); an Engram layer's projection and gate (its table rows read on the host at the step's start, a picture's and the pad token's rows masked); the attention's iHC mix and norm, the gated MLA (q's latent and norm, the latent KV row's norm and 3D RoPE into the card's cache, the indexer's keys, its pooled groups and each row's choice, the absorbed attention with the sinks, the sigmoid gate, o, the post norm), the write back; the FFN's mix and norm; a dense layer's MLP, or a MoE layer's router (sigmoid, the bias for the pick, the top 16, their norm and scale) and the latent rows.
- **The host, once a MoE layer:** the routes into the routing history, the routed experts (the tier's resident ones in one batch while the CPU computes the rest from the RAM cache), their sum back up; the card computes the shared expert meanwhile. A prompt chunk's frame also lets the tier read the experts it will likely stream while it runs.
- **Graphs:** every op reads the step's positions on the card (the step buffer: the first row's slot, the indexer groups to pool, each row's three RoPE positions and Engram mask), so each layer's decode frame is recorded once and replayed as a CUDA graph, what #3231's graph manager proposed. `HY4_CC_GRAPH=0`: the ops one by one.
- **The state:** the host's KV rows and index keys stay canonical (each step's new rows come back with its last frame); the card's caches (the attention's KV copy, the index keys and gates, the pooled keys, every slot's positions) are valid up to a watermark that a rollback lowers and a step after CPU steps catches up. A failed frame leaves the host's state as the step found it: the CPU runs the step again and the chain stays off.
- **Not here:** the DFly drafter's verify (it reads every row's hidden state and the target layers' choices on the host): the chain is off with `COLI_DFLASH`. `COLI_CUDA_CHAIN=0`: never.

bf16 matrices (fmt 9, Hy4's trunk) had no fast product on CUDA: `quant_matmul` read them two bytes a thread, a block a row, and a prompt chunk's rows each read the matrix again. A decode step's rows now take a warp GEMV (a lane 16 bytes a step) and a prompt chunk's TF32's tensor cores, where bf16 is exact (`COLI_CUDA_BF16_GEMV=0`: the old kernel).

A decode step's CPU experts (those neither the card nor the tier's batch takes, about half on this machine) now run in two parallel regions, every gate and up row of all of them and then every down row (`hy4_cpu_experts_row`), instead of three regions an expert; a step's Engram rows are read in parallel; and the CUDA tier counts the chain's bytes (`chain_bytes`) with a 256 MiB reserve beside its own instead of 2 GiB. `make CUDA=1 cuda-hy4c-check` holds every Hy4 op and the bf16 products to the CPU's arithmetic; the tiny model's oracle (`tests/hy4_flash_oracle_harness.py`) runs with `COLI_CUDA=1` on the chain too.

AngelSlim's Hy4-Flash IQ2_AH (135 GB) at 8192 positions, an RTX PRO 4000 (24 GB, PCIe 4.0 x8), an i5-13500 and 62 GB of RAM, `coli serve`, three 200-token answers and a 3,536-token document with a 120-token answer, two serves a side:

| | before (#3290) | matrices a call at a time (now) | the CUDA chain | the Vulkan chain |
|---|---|---|---|---|
| three answers, tok/s | 9.4-10.4 | 10.2-11.1 | 12.6-13.8 | 13.0-14.1 (after the first, 7.7) |
| a decode step | 94 ms | | 69 ms | |
| the document and its answer | 159 s | 122 s | 80 s | 93 s |

A decode step on the chain: 41 ms of the card's frames (the trunk's 8.95 GB at most of the card's bandwidth, about 21 ms of it, then the attention, the mixes and the tier's batches), 26 ms of the host's part (20 of them the CPU's experts, read from RAM at about 39 GB/s, and 4 the RAM cache's misses read from the disk). The CPU's share shrinks only with more of the card for the tier.

### Muse-Glimmer on CUDA: every layer on the CUDA chain (`muse_glimmer_cuchain.h`)

With `COLI_CUDA=1` and `COLI_CUDA_CHAIN=1`, Muse-Glimmer's layers run on the CUDA chain (`cuda_chain.cu`'s ops), the CPU's forward path unchanged until the chain's decision is recorded at startup:

- **Geometry:** hidden 6656, inter 19968, 52 layers, GQA 32 Q heads / 2 KV heads / hd 128, sliding window 2048 (layers where `i%4!=3`) with 13 global layers, softcap 20.0, output multiplier 0.19611613513818404.
- **Ops:** `CcAttn` for GQA attention, `CcAttnW` for the sliding-window layers (win=2048, sink logit), `CC_EW_SIGMUL` (op 9) for the attention gate, `cc_matmul_swiglu` for the dense SwiGLU, `CC_NORM_ADD1` for the weight+1 folded norms, `CC_EW_SCALE` (op 7) for the pre-softcap scale, and `ink2_softcap` (cap=20.0) for the logit softcap.
- **Softcap composition:** `CC_EW_SCALE` with `out_mult` FIRST, then `ink2_softcap` cap=20.0. Never reverse. Matches the CPU's `mg_logits` (`tanhf(l*m/cap)*cap`).
- **Build:** `make muse_glimmer CUDA=1 CUDA_ARCH=portable CUDA_STATIC=1` (the release's portable arch: sm_75 and newer). `COLI_CUDA_CHAIN=0` keeps the forward on the CPU.

## OLMoE on the card (`olmoe_cuda_chain.h`)

OLMoE-1B-7B is small enough to hold whole on a card (Q4_K_M: 3.9 GiB of experts and 0.6 GiB of
the rest), so a CUDA build (`make olmoe CUDA=1`, which `coli setup` makes on an NVIDIA card, and
`olmoe.exe` of the Windows CUDA package) with `COLI_CUDA=1` (`coli serve --gpu`) puts
every layer, every routed expert and lm_head on the device and runs a step of any rows as one
frame: the norms, q/k/v (one matrix where their forms agree), OLMoE's q and k norms over the
whole projection, RoPE, the new K/V rows into a float16 mirror, the attention, o_proj, the router,
its softmax and top-k, the experts and the residual adds, then the final norm and lm_head. The
dense matrices stay in their GGUF blocks (or f32), the experts in their blocks or the merged
checkpoint's int8 rows. It needs the whole model, a prompt chunk's scratch and the KV mirror in
the card's free memory, and declines otherwise (the CPU runs it), as with `KV_SLOTS` > 1.

While it runs, the device's KV cache is the one that counts: the host's catches up only when the
CPU needs it (a step the chain declines reads the missing rows down), and a device lost mid-step
rebuilds them on the CPU from the token ids the chain recorded, the CPU running from then on
(`COLI_CUDA_CHAIN_FAULT=n` fakes the loss at the n-th frame).

Measured on an RTX PRO 4000 (PCIe gen 4 x8), OLMoE-1B-7B-0125-Instruct Q4_K_M, `coli serve`,
tok/s:

| | prompt 1K / 3K tokens | decode after 1K |
|---|---|---|
| the CPU (before: no CUDA path) | 101 / 79 | 32.5 |
| this chain | 9798-10107 / 8584-8599 | 316.5-316.6 |
| our Vulkan chain, the same build | 4634 / 5140 | 275.0 |
| the reference GGUF engine, CUDA | 10690 / 8403 | 325.9 |

Where the time went, and what changed it (decode, a token): a RoPE reading its cos/sin table from
host memory over the bus took 22.5 us a call (0.7 ms of 3.9), now copied to the device a frame;
bringing every step's K/V rows down into the host's cache cost a 1K-token prompt more than its
kernels, now they stay on the device; q, k and v in one matrix (and the q and k norms and RoPE
in one launch each) took the decode from 293.6 to 315.0. `COLI_CUDA_CHAIN_QKV=0` keeps the three
matrices apart.

`tests/cuda_olmoe_compare.py` runs the tiny fixture's oracle on the CPU and on the device
(`KV16=1`, `COLI_CUDA_CHAIN_ROWS=3`, `COLI_CUDA_CHAIN_QKV=0`, `COLI_CUDA_CHAIN_FAULT=n`): the
reference's tokens and the last logits within 1e-5 of the CPU's.

## Inkling-2 on CUDA (`inkling2_cuchain.h`)

A CUDA build runs Inkling-2's dense matrices on the card a call at a time (its own small
backend, `backend_cuda_ink.cu`) and the attention, the attention residuals and the short
convolutions on the CPU. `COLI_CUDA_CHAIN=1` (`2`: prompts only) runs every layer on the card
instead, the twin of the Vulkan chain ([vulkan.md](vulkan.md#inkling-2-on-the-chain)): one
frame a layer on the chain's stream, the routed experts on the host (the CUDA tier's groups and
the CPU's share), the K/V cache canonical on the host. Its ops are `cuda_inkc.cuh`'s: Inkling's
short convolution, the attention with its relative-position bias, tau, window and sink, and
Inkling-2's residual mix, L2 clips and dynamic convolution (`make CUDA=1 cuda-inkc-check` holds
them to the CPU's arithmetic). The chain needs the backend's own tensors: at its first forward
each bf16 matrix is read back once, freed and uploaded as a GGUF's BF16 rows (the same bytes);
the per-matrix path then runs through those tensors where the chain declines a step.

For Inkling-2-Mini it is on by default (`COLI_CUDA_CHAIN` unset; `0` turns it off), with three
things the Small's runs did not have:

- the loop: layers 6-17 run three passes, each with its own K/V mirror and convolution states,
  the messages through the residual mix and the gates through `cc_ew`'s `CC_EW_LOOPGATE`, in the
  CPU's order (`ink2_layers_forward`);
- the routed experts in the frame: a decode step's rows (up to 8) route on the card (`cc_route`)
  and run the CUDA tier's residents there (`cc_moe` with SiTU-GLU, `CcMoe.act` 1), by address
  from the tier's table (`cut_dev_table`: `cu_xb.cu` writes each resident's `CcExpert`), so a
  decode step whose layers all have every expert on the card is one frame. A GGUF's NVFP4 experts
  keep each expert's global scale beside the table (`CcMoe.esc_off`) and go through an integer
  step of their own (`cuda_bd.cuh`'s `bdi_moe_has`); the int4 g64 container's rows are the tier's
  (`CcExpert.planar` 2, nibbles stored as v + 8). A layer with an expert elsewhere takes the
  host's step, as do TOPP and `ROUTE_TRACE`; `COLI_CUDA_CHAIN_MOE=0` sends every layer there;
- the attention of a decode step split over its positions (`COLI_CUDA_RELATTN_SPLIT`, on): a
  block a tile of 128 positions for each (head, row), then a join in tile order. A block a head
  walked every tile alone before, with only the heads' blocks on the card.

A backend from before these ops (`cc_ink2_caps`) leaves the Mini on the per-matrix path. Measured
on an RTX PRO 4000 Blackwell (24 GB, every expert of the model on the card), `coli serve`, about
570 tokens of prompt then 100 of decode, tok/s:

| Mini file | per-matrix | chain, experts on the host | chain, experts in the frame | + split attention |
|---|---|---|---|---|
| UD-Q4_K_XL | 106-107, 17.8-18.1 | 283-286, 20.0-20.6 | 283-286, 25.8-26.6 | 285-289, 40.9-41.1 |
| UD-IQ2_XXS | 110-114, 20.2-20.5 | | 305-312, 27.8-28.8 | 311-317, 46.3-46.5 |
| int4 g64 | 64-65, 16.0-16.3 | | 129-131, 23.7-24.4 | 131-132, 36.0-36.1 |

The short answers were the same text on every arm; on a 300-token code answer the split moves a
near tie 45 tokens in (the tiles' sums join in another order), as the per-matrix path and the
chain without it part after about 240. The tiny Mini fixtures match the CPU token for token on the
chain, the float ones' logits within 5e-5 and the int4 g64 container's within 2e-4; a GGUF's
experts in the frame quantize the activations as the CPU's integer form does, and against it
(`GQ_EXACT=0`) their logits stay within 2e-6 until a near tie parts the runs.

For the Small it stays off by default because it measured no faster there. On an RTX PRO 4000
with Inkling-2-Small int4 g64 (62 GB of RAM, the experts from RAM and disk), 64 tokens on three
prompts in the same session: 1.24-1.27 tok/s with it against 1.26-1.29 without, the same text.
The dense part of a run went from 4.7 to 3.4 s, but the routed experts and the reads took about
as much back (the chain and the expert tier share the card), and the first prompt pays about
4.5 s to move the matrices. The tiny oracles match token for token with it, their logits within
1e-5 of the CPU's.

## The decision engines

Laya (`laya.c`) and GLiNER2.5-Decide (`gliner_decide.c`) answer a decision with one forward
over the request's rows and generate no text ([systemone.md](systemone.md#decision-engines)).
In a CUDA build (`make laya gliner_decide CUDA=1`, which `coli setup` makes on an NVIDIA card, and
the Windows CUDA package's `laya.exe` and `gliner_decide.exe`) with `COLI_CUDA=1` (`coli serve --gpu`),
`decide_cuda.h` opens the device once the weights are loaded, uploads every matrix of the
encoder and of Laya's head as f32 (the checkpoint's values), and runs each forward as frames
of the CUDA chain, one submission a forward: the embedding rows go up, the activations stay on
the device, and only the rows the scorer reads come back (Laya's markers and each sequence's
first row, GLiNER2.5-Decide's `[L]` rows). The scorer, the act head and the classifier stay on
the CPU. It is `decide_vk.h`'s forward, op for op, on the chain's encoder ops (`cc_enc_*` in
`cuda_chain.h`, the arithmetic of `chain_enc.comp`): the LayerNorm with the residual add, a
matrix's bias and its GELU or ReLU, ModernBERT's GeGLU and RoPE, a type row per row, the
bidirectional attention over each row's range of rows with DeBERTa's two relative terms, and
those terms' products. The LayerNorm sums in double as the engines do, and the GELU is
`erff`'s.

The device is `COLI_GPUS`' first (device 0 without it); `COLI_CUDA_CHAIN=0` keeps the
forward on the CPU, and with `COLI_VULKAN=1` as well the Vulkan device takes it. A device lost
mid-forward (`COLI_CUDA_CHAIN_FAULT=n` fakes it at the n-th frame) leaves that forward and
every later one to the CPU, which recomputes it from the ids. Each request ends with
`[CUDA] <engine> chain: F forwards on the device ..., N on the CPU`.

Measured on an RTX PRO 4000 (the CPU an i5-13500, 6 performance-core threads), the release
checkpoints, requests of 12 questions over a 1,700-character email:

| | CPU, a request | CUDA, a request | the decisions | probabilities |
|---|---|---|---|---|
| Laya (ModernBERT-large, 28 layers; 6,144 rows a request) | 11.4-13.0 s | 0.69 s | the CPU's | within 3.3e-6 |
| GLiNER2.5-Decide (DeBERTa-v3-large, 24 layers; one sequence of about 1,100 rows) | 2.0-2.6 s | 0.16-0.21 s | the CPU's | within 5.4e-7 |

`tests/test_cuda_chain.cu` checks every encoder op against a CPU reference;
`tests/cuda_decide_compare.py laya|gliner` runs each tiny fixture's cases on the CPU and on
the device and holds the answers to the CPU's (the decisions, the refusals, every
probability within 1e-5), with `COLI_CUDA_CHAIN_FAULT=n` a loss in the middle of the run.

## Kernels that start while the one before ends (`COLI_CUDA_PDL`)

A decode step runs its kernels one after another on one stream: about 800 a token on
Qwen3.6-35B, 300 on OLMoE. With a plain launch the device sits idle between two of them while
the next grid is set up and the last blocks of the one before drain. On sm_90 and later the
chain's kernels start through programmatic dependent launch (`coli_launch`,
`backend_gpu_compat.h`): the next kernel is set up while the one before ends, and its first
statement waits on the device (`griddepcontrol.wait`) until the grids before it have completed
and their writes are visible. Each kernel reads and writes what it did after a plain launch, so
every result keeps its bits.

It covers the CUDA chain's ops, the GGUF block GEMVs, and the backend kernels the chain reaches:
the dense GEMVs and GEMMs of every format, the routed experts' kernels, their sort and their
sum. HIP, cards before sm_90, a build whose code for the card was compiled below sm_90, and the
legacy default stream launch plainly. `COLI_CUDA_PDL=0` does so everywhere.

Measured on an RTX PRO 4000 (sm_120), alternating server starts, `dev` against this, tok/s:

| | decode after 1K | decode after a long prompt | prompt |
|---|---|---|---|
| Qwen3.6-35B UD-Q4_K_M, every expert on the card | 101.1-102.3 -> 103.8-104.1 | 18K: 90.1-90.9 -> 92.4-92.7 | the same |
| Qwen3.6-35B, colibri's int8 trunk and int4 experts | 105.0-105.5 -> 109.8-110.0 | 18K: 93.8-94.0 -> 97.2-97.4 | the same |
| OLMoE-1B-7B Q4_K_M | 312.5-313.4 -> 322.4-322.8 | 3.8K: 239.8-240.6 -> 246.4-247.0 | the same |
| Qwen3.8-Flash-Next IQ2_XS with the host pool | 40.8-41.1 -> 40.8-42.2 | 4.8K: 29.3-29.4 -> 28.7-30.0 | the same |

The prompt column compares `COLI_CUDA_PDL=0` and `1` on one build, three alternated starts
each (OLMoE: prompts of 1K and 3.4K tokens; Qwen3.6: 1K and 4.4K). Letting each kernel release
the next one at its start (`griddepcontrol.launch_dependents`) measured slower: Qwen3.6
103.3 / 102.7 tok/s after 1K against 104.8 / 103.9 with the wait alone.

## Per-launch accounting with Ledger (`LEDGER_OUT`)

[Ledger](https://github.com/sec4si/ledger) is an `LD_PRELOAD` CUPTI library that records the
parameters of every kernel launch and every memory copy in a window and resolves their pointers
against the program's memory map: which launch read which weight, which copy carried which
expert, how much copy time no kernel ran alongside. The CUDA backends write that memory map, and
open the window, when `LEDGER_OUT` is set; without it nothing is recorded and nothing changes.

```sh
LD_PRELOAD=<ledger>/capture/libledger.so LEDGER_OUT=out COLI_LEDGER_WINDOW=8:32 ./colibri ...
python -m ledger.transfers out --steps 32        # copies by region and direction
python -m ledger.analyze out --steps 32 --ceiling-gbps <measured>
```

- Each backend writes `$LEDGER_OUT/regions-<pid>-cuda.json` (`backend_cuda.cu`) or
  `-dsv4.json` (`backend_cuda_dsv4.cu`) after a generated token whenever its allocations changed:
  weights and scales, expert slots, KV and recurrent state, the pipe's buffers and the scratch the
  copies stage through. Names carry the layer (`layers.12.experts.40.weight`,
  `layers.3.kv_ring`) where the engine or the backend knows it; a slot whose expert changes with
  each refill is named as the slot (`experts.dev0.slot.17.weights`); a tensor no engine named yet
  is `tensor.<n>`, with its shape and dtype.
- `COLI_LEDGER_WINDOW=<skip>:<take>` brackets `take` generated tokens after the first `skip`
  with `cudaProfilerStart`/`cudaProfilerStop`, which is Ledger's window. A token is counted
  where the engine emits it, and the map is written there too: GLM (`colibri.c`), Qwen3.6 and
  DeepSeek V4 do it; the other CUDA engines do not call the backend's step yet, so they write
  neither.
- The map is off under HIP. Kernels that take their pointers from a table in device memory (the
  routed-expert kernels of the CUDA chains) are not resolved by Ledger; their copies are.

## Notes and limitations

- Text-mode timing reports prefill separately from decode.
- MTP speculation defaults off on CUDA (cold draft routes increase expert
  traffic); explicit `DRAFT=n` overrides. Since #294, `SPEC_PIN=1` keeps
  draft/verify kernels consistent when speculation is on.
- Devices use independent contexts; a single expert is not sharded. Kernels are
  correctness-first custom kernels.
- Profile quality matters more than raw VRAM capacity: the same 150 GB tier
  measured 0.94–1.64 tok/s hot-first vs 0.29 tok/s filled without routing heat.
- The GPU tier earns its VRAM only when the CPU is the weak link — a tuned
  AVX-512 CPU can match a 5090 on expert matmul
  ([#101](https://github.com/JustVugg/colibri/issues/101)).

## Reproducible backend A/B without the full checkpoint

```bash
cd c
python tools/make_glm_bench_model.py --output /nvme/colibri-bench-medium --device cuda
python tools/benchmark_cuda_fixture.py --model /nvme/colibri-bench-medium --gpu 0
```

The 313M-parameter fixture has random weights and is not a language model. It
preserves the real MLA/MoE/streaming shapes to compare CPU streaming, dense-only
CUDA, CPU hot-store, and CUDA hot-expert execution with identical replay tokens.

### Direct DeepSeek V4 builds and older toolkits

`make -C c -f Makefile.deepseek-v4 deepseek-v4 CUDA=1` checks the selected
`NVCC` toolkit version before compiling the cuBLASLt block-scaling path.
That path requires CUDA 12.8 or newer. An older or unrecognized version stops
with a diagnostic; it does not silently change the requested configuration.
Use a compatible toolkit, or explicitly pass `NO_TC=1` to compile the generic
path without that check. GPU architecture support and the separate DeepGEMM
requirements still apply. CPU-only builds do not probe CUDA.
