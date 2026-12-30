# Inkling (Thinking Machines 975B MoE) on colibri

`c/inkling.c` runs [Thinking Machines Inkling](https://huggingface.co/thinkingmachines/Inkling)
(975B total / 41B active, Apache 2.0) with colibri's expert-streaming approach:
dense weights resident (RAM or VRAM), routed experts streamed from disk with an
LRU + pinned cache. Audio input is supported when the audio tensors are present
(see [Audio input](#audio-input-dmel) below); the vision encoder and the MTP
head are not loaded. The same engine runs
[Inkling-2-Small](#inkling-2-small) (594B total / 17B active) and
[Inkling-2-Mini](#inkling-2-mini) (26.4B total / 3.4B active, its middle layers run three
times), from their GGUFs or from the official checkpoints converted to int4 g64.

## Quickstart

Pre-converted weights (int4 experts + bf16 residents, 514 GB as Hugging Face lists the repository):

```sh
hf download nbeerbower/Inkling-colibri-int4 --local-dir ~/Models/inkling_i4
```

or convert the original bf16 checkpoint yourself (shard-resumable; `--watch`
converts while the download is still running):

```sh
python3 c/tools/convert_inkling_int4.py --indir <bf16-checkpoint> --outdir ~/Models/inkling_i4
```

Build and run:

```sh
make -C c inkling                # pure CPU (dependency-free, like glm)
make -C c inkling CUDA=1         # + bf16 residents in VRAM (needs ~37 GB free)

SNAP=~/Models/inkling_i4 ./c/inkling -p "The capital of France is" -n 64
```

Requirements: ~120 GB RAM (CPU build keeps ~86 GB of bf16 residents in RAM;
the CUDA build moves them to VRAM and uses the freed RAM for a larger expert
cache), NVMe storage for the snapshot.

## If you have less RAM than that

The pre-converted container has **int4 routed experts but bf16 dense weights**, and
the dense set is resident: every token needs all of it. Measured on the real
snapshot it is **49.4 GB**, and `load_w` expands bf16 to f32 while loading, so the
peak is ~99 GB. Below roughly 64 GB of RAM the process dies before it generates
anything.

Quantizing just the dense set to **int4-gs64** brings it to **15.3 GB**, which fits a
25 GB box. One pass over the shards, originals untouched, ~14 minutes:

```sh
python3 c/tools/convert_inkling_dense_int4.py --dir ~/Models/inkling_i4 --plan   # estimate first
python3 c/tools/convert_inkling_dense_int4.py --dir ~/Models/inkling_i4

mkdir -p ~/Models/inkling_i4/dense-int4g64
mv ~/Models/inkling_i4/dense-int4g64.safetensors \
   ~/Models/inkling_i4/dense-int4g64/dense.safetensors
```

The engine picks the container up automatically (it prints `[dense] container
int4-gs64: …`); `INK_DENSE_Q4=0` ignores it and goes back to bf16. **With enough RAM
you do not need any of this** — leave the container out and nothing changes.

Quantization error, measured against the real bf16 weights:

| Tensors | Format | Rel. L2 error |
|---|---|---|
| attention, shared experts, dense MLP | int4-gs64 | ~11% |
| `embed_tokens`, `lm_head` | int8 per-row | ~0.9% |
| norms, biases, router, conv1d | untouched | 0 |

11% is what 4 bits costs on this weight distribution (quantization noise ≈ 0.135σ for
16 levels over ±amax in groups of 64) — not a defect of the conversion. It is enough
for coherent output: the 975B answers correctly on a 25 GB host. `embed`/`lm_head` are
kept at int8 because they enter *every* token. `ATTN_BITS=8` moves attention to int8
too (error 11% → 1.1%, +4 GB) if you would rather spend the RAM.

**Speed, honestly:** with only ~8 GB left for the expert cache after the dense set,
residency is ~1.7% of the 464 GB expert bank, so decode is disk-bound — tens of
seconds per token on a single NVMe, not interactive. This path is what makes the model
*runnable and testable* on a small host, not fast. Pinning (`PIN`) and a larger cache
help in proportion to the RAM you can give them.

## Inkling-2-Small

[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)
(594B total / 17B active, Apache 2.0) is a new architecture on the same engine: 48 layers of
384 routed experts (top 8, no shared expert, no dense layer), 40 sliding-window layers and 8
global ones, attention residuals over blocks of six layers, short convolutions after attention
and after the MLP. The engine reads it under the official tensor names, its vision tower
included ([pictures](#inkling-2-pictures) below), and its MTP drafter with `INK2_MTP=1`
([below](#inkling-2-the-mtp-drafter): the same text, slower on a machine that reads experts from
the disk).

Two ways to run it:

- **A GGUF.** unsloth's files ([unsloth/Inkling-2-Small-GGUF](https://huggingface.co/unsloth/Inkling-2-Small-GGUF))
  import like any other ([gguf.md](gguf.md)); point `coli import` at the first part:

  ```sh
  ./coli import ~/models/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf   # every part next to it
  ```

  The vision tower is its own file in the repo, `mmproj-F16.gguf` (0.66 GB; BF16 and F32 too):
  put it next to the parts (or name it with `--mmproj`) and the import links it and writes the
  tower's `vision_config`. The engine reads it under the checkpoint's names: the same values
  as the checkpoint's tower, the patch embedding a convolution there that it takes in the
  checkpoint's pixel order. UD-IQ1_S with it, the red square and blue circle of the pictures
  section below: "The image contains a red square and a blue circle."

- **The official checkpoint as int4 g64.** Thinking Machines publish the experts in NVFP4
  (layers 0-39) and MXFP8 (layers 40-47), 393.5 GB. `c/tools/convert_inkling2_int4.py` turns
  them into colibri's int4 with one f32 scale per 64 weights (the planar layout of
  `expert_ffn.h`) and copies every other tensor as it is, one `layer-NN.safetensors` per layer:

  ```sh
  hf download thinkingmachines/Inkling-2-Small --local-dir ~/Models/ink2-nvfp4
  python3 c/tools/convert_inkling2_int4.py --indir ~/Models/ink2-nvfp4 --outdir ~/Models/ink2-int4g64
  ```

  The container is 347.6 GB (the MTP drafter's 3.4 GB included). Without room for both, run
  the converter next to the download with `--watch --delete-src`: each layer is converted as soon as its shards are complete, and
  a shard is removed once every output that reads it is written. `--min-free-gb N` (default
  20) waits before a write would leave less than N GB free (without `--watch` it stops
  instead). A second run converts only what is missing. The MTP drafter goes to `mtp/`
  untouched.

  Relative L2 error against the source weights, measured on every layer of the real
  checkpoint: 9.5-9.7%. The scale of each group of 64 is the one of nine candidates around
  absmax/7 and absmax/8 with the least squared error; absmax/7 alone gives 11.3%.

Build and run as for Inkling:

```sh
make -C c inkling                # CPU
make -C c inkling CUDA=1         # + the expert tier and the dense matrices on a CUDA card
make -C c inkling VK=1           # + the same on Vulkan (run with COLI_VULKAN=1)

SNAP=~/Models/ink2-int4g64 ./c/inkling --chat -p "What is the capital of France?" -n 64
```

`--chat` and the gateway (`coli chat`, `coli serve`, `coli web`, model id
`inkling-2-small-colibri`) use Inkling-2's own template: the effort level goes in a system
message before the first message, and with thinking off the model's turn is opened for it as
text. Tools as the template declares them: the specs in a `tool_declare` system message before
everything else, a call a model message of its own under the tool's name
(`<|content_invoke_tool_json|>` and `{"name": ..., "args": {...}}`), a result a tool message
under the name of the call it answers; streamed or not, OpenAI's and Anthropic's APIs, and
`tool_choice` (`required` or a name adds the instruction the other families get). With tools
declared the model opens its turn itself even with thinking off: a turn opened as text never
called a tool, and it reasons a few words first (they come back as `reasoning_content`). The
engine's repetition penalty is off for Inkling-2 (`REP_PEN`): a call repeats the declaration's
tokens, and with the penalty it came out broken.

On a GPU, the CUDA build (`CUDA=1`) or the Vulkan one (`VK=1`, `COLI_VULKAN=1`):

- the routed experts go to the expert tier, CUDA's or Vulkan's
  ([vulkan.md](vulkan.md#the-routed-expert-tier-vk_tierc)): the history's hottest at start, then
  the ones the CPU computes as you chat, while the CPU computes the rest from its RAM cache.
  The int4 g64 container's experts go up as they are; a GGUF's as the file has them. A GGUF's
  NVFP4 layers keep each expert's global scale outside its blocks (one number for gate and up,
  as the checkpoint's w13 has one amax an expert); the engine folds it into the row the device
  reads and into the pair's weight.
- the dense matrices (the attention projections, its gate and the unembedding) go to the
  device: bf16 rows, or a GGUF's blocks as the file has them (Q6_K and Q8_0 in unsloth's). With Vulkan the layers run as a dense chain there (`COLI_VK_CHAIN`, on by default on
  a discrete GPU, [vulkan.md](vulkan.md#inkling-2-on-the-chain)): the attention, the residual
  mixes and the convolutions on the device, one frame a layer, the routed experts on the host;
  with CUDA, or `COLI_VK_CHAIN=0`, the matrices go a call at a time and the rest runs on the CPU
  (a CUDA build has the same chain, on by default for Inkling-2-Mini with its experts in the
  frame, and with `COLI_CUDA_CHAIN=1` for the Small, where it measured no faster:
  [cuda.md](cuda.md#inkling-2-on-cuda-inkling2_cuchainh)).
- the RAM cache's pinned experts that the tier holds go back to its LRU after the warm start,
  so that RAM and VRAM hold different experts. The tier's host pool is off for Inkling-2
  (`COLI_VK_TIER_HOST=1` turns it on): the RAM it takes from the expert cache cost more than
  the device gained (numbers below).
- a build with both backends runs Inkling-2 on Vulkan, as it runs Inkling (`COLI_VULKAN=0`
  keeps CUDA): measured ahead below.
- on a Mac, `INK2_METAL=1` beside `COLI_METAL=1` sends the int4 g64 container's routed experts
  to the Apple GPU in batched blocks, as Inkling's go (`backend_metal.mm`: the planar rows as
  format 9 and Inkling-2's softcapped SwiGLU); the rest runs on the CPU. It has not run on a
  Mac yet: CI compiles it, and the format's loop transcribed to C matches `xf_dot_f32_ref`
  within 1e-5, but no Metal device here executes it. So it stays off unless asked, and a
  GGUF's experts stay on the CPU.

Measured on an RTX PRO 4000 Blackwell (24 GB), an i5-13500 (the engine's six P-cores) and
62 GB of RAM, the container on two NVMe in RAID0: `--chat`, a prompt of 26-27 tokens and 64
generated, three prompts, the expert history of earlier runs:

| Build | Prompt | Decode | Decode, reads first (`INK_FILL_ASYNC=0`) |
|---|---|---|---|
| CPU | 16.1-16.6 s | 1.15-1.19 tok/s | 1.11-1.12 tok/s |
| CUDA (`CUDA=1`) | 14.8-15.6 s | 1.64-1.68 tok/s | 1.50-1.56 tok/s |
| Vulkan (`VK=1`, `COLI_VULKAN=1`) | 14.6-16.3 s | 1.89-1.92 tok/s | 1.43-1.81 tok/s |

A decode step reads the experts it misses on a thread of its own while the CPU computes the
ones it found in RAM, then computes the read ones (`INK_FILL_ASYNC`, on by default); before,
it read them all first. The two columns are the same session, each prompt run both ways one
after the other (and again in the other order); the fill the step waits for went from 29-38 s
of a run to 19-24 s. The prompt that gains most (1.43-1.44 -> 1.91-1.92 on Vulkan, both orders)
is the one whose experts come most from the disk. Each expert's output has a row of its own and
the CPU's sum keeps its order, so the bits do not change: the oracles match either way.

At this size the disk sets the pace: of the routed experts the card's 587 serve 24%, the RAM
cache 48%, and the other 28% come from the disk (17.9 MB an expert, 2.7-3.1 ms each with
`INK_FILL_THREADS` readers), about half of a decode step. unsloth's UD-Q2_K_XL GGUF (191 GB,
its experts about half the bytes) ran the CPU build at 1.40 tok/s here on 8 tokens, before the
GPU tiers and the reads above. UD-IQ1_S (171.7 GB, IQ1_S and IQ3_XXS experts), 48 tokens on two
prompts: the CUDA build 2.80-2.87 tok/s with its 289 dense matrices on the card (4.93 GB), 2.09-2.14
before they went up (the attention on the CPU, 6.6 s of a run against 1.4), the Vulkan build
2.75-2.82 tok/s, the CPU 1.84. The host pool on
(`COLI_VK_TIER_HOST=1`) gave CUDA 1.27-1.29 tok/s against 1.60-1.61 off, and Vulkan 1.33-1.41
against 1.26-1.63, before the pieced reads.

The CUDA build's CPU used to compute its share of the experts more slowly than the Vulkan build's
(0.72-0.76 ms a pair against 0.52, the same experts, the reads first): a CUDA build of the engine
left out the OpenMP tuning every other build takes (an active wait, a thread a core), because
Inkling's 727 dense calls a token on the CUDA backend starved its driver with a spinning team. It
was the binary, not the card: with `NOGPU=1` the same build took 0.72 ms a pair. A CUDA build now
takes the tuning for Inkling-2 (the snapshot's `config.json` says so before the engine re-executes
itself). The same session, 48 tokens on two prompts: 1.55-1.59 -> 1.91 tok/s, as the Vulkan build.

Inkling keeps the exception, measured: Inkling-Small (sabrewing-engine's int4 container, 141 GB)
with the CUDA build on the same machine, its dense matrices on the card, 48 tokens on two prompts,
each setting twice in rotation, decoded at 1.33-1.37 tok/s with the tuning against 1.35-1.39
without it and 1.36-1.39 with the binding alone. Its tiny oracle matches 24/24 either way.

### Inkling-2: pictures

The container carries the vision tower (`model.visual.*`, 655 MB, the converter copies it), and
the engine loads it with the rest: a ViT of 23 layers, 1024 wide, 20-pixel patches merged 2 x 2,
so that each 40 x 40 tile of a picture is one token of the prompt (`c/inkling2_vision.h`). The
gateway takes pictures in user and tool messages, as the template does (`image_url` parts,
data URIs), and prepares them as Inkling-2's processor does (`c/tools/inkling2_image.py`, Pillow
and numpy): the picture keeps its size, padded to whole tiles, transparency on the processor's
checkerboard. A picture of more than 256 tiles (`INK2_MAX_IMAGE_TOKENS`) is scaled down until it
fits, since the tower runs on the CPU and the prompt pays for every tile. One picture a request.

A picture of 320 x 200 (5 x 8 tiles) went through the tower in 0.51 s on the machine below, and
the model described what it showed (two shapes, their colors and places). An engine started
from a container without the tower says so at its handshake, and the gateway refuses pictures by
name.

### Inkling-2: the MTP drafter

The checkpoint ships a drafter (`mtp/mtp.safetensors`, 3.4 GB), and `INK2_MTP=1` decodes with it
(`c/inkling2_mtp.h`). transformers has no drafter for Inkling-2, so the engine reads it from the
papers its config names and the tensors' shapes:

- the DFlare drafter (block diffusion over the target's states): eight of the target's streams
  (`target_layer_ids`, counted as transformers' hidden states) fused per drafter layer by a
  softmax of `fuse_weight` and an RMSNorm, projected to each layer's context keys and values
  (`k_proj_ctx`, `v_proj_ctx`). A block of 8 rows at the decode position, the target's token and
  `mask_embed` in the others, through five Qwen3-like layers that see the context and the whole
  block;
- DSpark's sequential head (`markov_head_type` `rnn_hidden`): over the block's rows in order, a
  state updated from the previous token (`markov_w1`), the row and the previous token's
  embedding, whose output (`hidden_out`) adds to the row before the target's `lm_head`.

Which streams the ids name and the head's fourth input were chosen by measurement: the drafts of
every position of two real generations, from the target's own states, against the target's next
tokens. The forms that read the papers most directly kept 1.37 and 4.35 tokens of a block of 7
(prose and code); the ones in the engine 1.45 and 4.65.

One forward verifies the target's token and the drafts, and the target's greedy token after each
row decides how many stay. A rejected draft leaves the convolution banks and the sliding layers'
rings past what stays: they come back from a snapshot, and the kept rows run again. So the text
is the target's own. On the CPU it is the same bits with and without the drafter, at every
`INK2_MTP_K` (its kernels compute a row the same way whatever rows run beside it: the tiny
oracle 24/24, and two served requests of the real model the same text both ways). On a GPU the
verify's rows go through the kernels for several rows, whose sums round differently from one
row's, so a near tie can go the other way: the runs below gave the same text, and one served
request in four wrote `if n < 2` where the other three wrote `if n <= 1`. It runs
for greedy decoding (`--chat -p`, the oracle harness, and served requests at temperature 0 with
`REP_PEN=1` and one KV slot); the dense chains stay off with it.

Measured on the machine below with the int4 g64 container and the CUDA build, 64 tokens (the
same text in every run):

| Prompt | Without | 1 draft | 3 drafts | 7 drafts |
|---|---|---|---|---|
| Code | 1.86 tok/s | 1.69 tok/s (29 of 34 kept) | 1.55 tok/s (3.32 tokens a verify) | 0.98 tok/s (4.92 tokens a verify) |
| Prose | 2.01 tok/s | | 1.16 tok/s (2.44 tokens a verify) | |

The drafter is good, the verify is what costs: a forward over n rows at the decode position took
about n decode steps (1.9 s for four rows against 0.53 for one), because every row brings experts
of its own and most of a step is reading them. So it stays off by default. The drafts kept do
not depend on the machine (3.32 tokens a verify of 4 on the code prompt); what a verify costs
where the experts sit in memory has not been measured.

Validation: `c/tools/make_tiny_inkling2.py` builds a random-weight model with transformers'
`Inkling2ForCausalLM` (sliding and global layers, two blocks of the attention residuals, every
parameter drawn at random) and its oracle, and the engine reproduces it token for token; `--g64`
and `--int4-ref` do the same through the converter, from a fabricated NVFP4/MXFP8 checkpoint to
the container. A GGUF as unsloth's lay it out (`tests/test_gguf_import.py`: folded convolutions,
queries by layer, the NVFP4 layers' experts without their global scale) reads as the checkpoint
it was written from, tokens and logits. CI runs these (`inkling2-oracle`), and the expert tier
against the CPU on Lavapipe for the f32 fixture, the container and a Q8_0 GGUF
(`tests/vulkan_engines.sh inkling2`). `tests/test_inkling2_kernels.c` holds the bf16 and int4 g64
kernels to their references. The gateway's renderer matches the official chat template's output.
`--vision` adds a tiny random tower (`Inkling2ForConditionalGeneration`) and one 2 x 3-tile
picture among the prompt's tokens; the engine's generation matches transformers' token for token
(CI runs it), and the last prompt position's logits agree to 3e-6. `tests/test_inkling2_chat.py`
holds the picture preparation to the processor's rules.

## Inkling-2-Mini

[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(26.4B total / 3.4B active, Apache 2.0) is Inkling-2 at a smaller width (2304, 24 layers of 128
routed experts, top 8, four global layers) with a loop: layers 6-17 run three passes with their
weights shared, so a token goes through 48 layers (5.4B effective active parameters a token, the
model card says). In the engine (`c/inkling2.h`, `ink2_layers_forward`):

- every pass starts from the stream that entered the loop and keeps K/V rows and convolution
  states of its own: the engine counts 48 *state layers*, the checkpoint's 24 and the loop's
  layers twice more (`n_state`, `ink_sl`), and every cache, ring, prefix-store part and
  snapshot runs over them;
- from the second pass each loop layer takes four messages, the mixes (with its four queries,
  `middle_cycle_cross_pass_queries` and `_kv_queries`) of the previous pass's block states, its
  first one left out, and of its output;
- a low-rank gate (`controllers.{attn,k,v,mlp}`, rank 64) mixes each message into an input:
  `z = W [unorm(h); unorm(m)]`, `(1 - tanh(F z)) h + tanh(G z) m`. A sliding layer gates its one
  attention-residual mix three ways (q, k and v, then each normed on its own), a global layer
  its three mixes, and the MLP's input mix before its norm.

Two ways to run it, as for the Small:

- **A GGUF.** unsloth's files ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF),
  UD-IQ2_XXS 8.5 GB to UD-Q4_K_XL 17.6 GB) use llama.cpp's later `inkling2` names: the short
  convolutions as the checkpoint has them (a global layer's static taps in convolution order),
  the relative bias transposed, an expert's gate and up rows in one tensor, the loop's gates under
  `blk.N.loop_*`, and a `block_count` of 48 that counts the passes. `coli import` writes the 24
  layers and the loop; UD-Q4_K_XL keeps the release's NVFP4 experts byte for byte (layers 0-19)
  and holds 20-23 as Q8_0. `mmproj-F16.gguf` next to it (projector `inkling2v`) brings the
  pictures:

  ```sh
  ./coli import ~/models/Inkling-2-Mini-UD-Q4_K_XL.gguf      # mmproj-F16.gguf next to it
  ```

  The repo's `Mainline_Support/*.gguf_file` hold the same tensors byte for byte in mainline
  llama.cpp's `inkling2_loop` layout, and import the same way (renamed to `.gguf`, or as they
  are): the metadata under `inkling2_loop.*` with a `block_count` of 24 and the loop as
  `loop.count/start/end`, the gates as `blk.N.loop_{q,k,v,ffn}_ctrl_*` (the checkpoint's attn, k,
  v and mlp) and a loop layer's four message queries in `blk.N.loop_msg_query`. Either file of a
  quant gives the same `config.json` and the same answers: UD-IQ3_XXS decoded 100 tokens at
  43.9-44.0 tok/s on CUDA from both (machine D, below), 42.3 on Vulkan.

- **The official checkpoint as int4 g64**: `c/tools/convert_inkling2_int4.py` as for the Small
  (19 GB of NVFP4 and MXFP8 experts in, 18 GB out, 9.6-10.0% relative error on every layer; the
  loop's tensors and the drafter pass as they are).

Measured on machine D (an i5-13500 with 62 GB and an RTX PRO 4000 Blackwell, 24 GB) through
`coli serve`, prompt in tok/s at about 570 tokens, then 100 tokens of decode, two runs each; every
expert of the model fits on the card:

| Model | CUDA | Vulkan | CPU (6 threads) |
|---|---|---|---|
| UD-IQ2_XXS (8.5 GB) | 310.6-316.9, 46.3-46.5 | 275.3-284.0, 46.0-46.2 | 16.3-16.4, 8.4 |
| UD-Q4_K_XL (17.6 GB) | 285.4-289.3, 40.9-41.1 | 270.1-276.5, 39.2-39.4 | 18.2-18.8, 8.0-8.1 |
| int4 g64 (18 GB) | 130.9-132.1, 36.0-36.1 | 314.6-327.6, 36.3-36.4 | 14.6-14.7, 6.1-6.2 |

Vulkan runs the dense chain with the loop (`c/inkling2_chain.h`: the passes' own K/V mirrors and
convolution states on the device, the messages through `chain_ink2`'s mix and the gates through
`chain_ew`'s `LOOPGATE`), and a decode step is one frame: every layer routes and runs its experts
on the device (`vk_dmoe.h`; a GGUF's NVFP4 experts with their global scales in the table's entries
and through the block step decoder), and the attention splits its positions over workgroups. Before
those three the same decode was 19.7-20.3, 14.8-15.2 and 18.1-18.5 tok/s. A prompt's experts are
the tier's, through its grouped GEMMs (SiTU-GLU on the block formats' too, NVFP4 among their
types): the GGUFs' prompts read at 51.5-54.2 and 32.2-32.9 tok/s before. On the CPU a GGUF's NVFP4
experts are held in the 16-row interleaved form (`GQ_NVFP4_R16`): UD-Q4_K_XL went from 10.9 and 6.4
to the line above. CUDA runs the same chain (`c/inkling2_cuchain.h`, on by default for the Mini):
the loop, the experts in the frame from the CUDA tier's table (SiTU-GLU, NVFP4 through an integer
step of its own) and the split attention; the per-matrix path it replaced measured 109.5-114.0 and
20.2-20.5, 107.7-108.2 and 18.3-18.6, 64.4-65.4 and 16.0-16.3 ([cuda.md](cuda.md#inkling-2-on-cuda-inkling2_cuchainh)). Every answer above was the same: "The train arrives at 17:25.", then a palindrome
check in Python. A picture (64 x 48, red on the left, blue on the right) with each of the three:
"The picture has red and blue. Red is on the left." (UD-Q4_K_XL), "The picture has two colors:
red and blue. The red color is on the left." (UD-IQ2_XXS and int4 g64).

**A prompt chunk's experts in the frame.** Both chains now run a prompt chunk's routed experts on the
device too, a chunk one frame, instead of waiting for the device at each of its 48 steps while the
tier ran the experts from the host. On CUDA the backend's f16 tiles take SiTU-GLU and the NVFP4
layers' global scales (and NVFP4's blocks on the hcm tiles), `CC_INK2_MOE_ROWS`; on Vulkan the
chain's grouped GEMMs take them, the scales from the expert table's words 19 and 20, a chunk 1024
rows at most. `COLI_CUDA_CHAIN_MOE_ROWS=0` and `COLI_VK_CHAIN_MOE_ROWS=0` keep the host's step. A
2934-token document through `coli serve` on machine D, prompt tok/s (its tokens over the time to the
first token), the decode of four 256-token answers beside:

| Model | CUDA before | CUDA | Vulkan before | Vulkan |
|---|---|---|---|---|
| UD-Q4_K_XL | 333, 42.5-43.2 | 1212, 42.5-43.2 | 290, 40.4-41.1 | 830, 40.1-40.6 |
| UD-IQ2_XXS | 350, 48.3-48.9 | 942, 47.7-49.3 | 290, 47.6-48.4 | 810, 47.1-47.7 |

The document's 16-token answer is the same in all of them. A short prompt's answer can take another
word at a near tie, as the tiles sum in another order than the tier's GEMMs (on UD-Q4_K_XL the code
answer on CUDA now matches the Vulkan one, which it did not before).

**Two cards on CUDA.** `coli run --gpu 0,1` gives the engine its card (`GPU_DEV`, the first index)
and the expert tier a second one (`COLI_VK_DEV2`, the second index). The tier then holds the experts
the first card has no room for on the second card. Where the first card holds every expert, the tier
says so and stays on one card.

The dense chain used to keep every routed expert out of the frame once the tier had a second card.
The tier then handed most of the second card's rows to the CPU: 34 rows went to that card in a
256-token answer. Now the chain runs the second card's experts there, in the frame:

- the chain's card copies the layer's rows and routes to the second card;
- the second card runs its experts with its own table, the NVFP4 scales included;
- it copies their rows of down's output back. A prompt chunk's rows are put in slot order first.
- the chain's card sums every slot in rank order. A decode step uses `cc_moe_merge`, then the join with
  both cards' table. A chunk uses `cc_moe_join_peers`.

It is one card's sum of the same rows, so one card's bits. The copies between the cards are no graph's,
so the chain runs its steps one by one there (`INK2_CC_GRAPH`). On one card that costs 29.0 -> 28.1
tok/s. `COLI_CUDA_CHAIN_PEER=0` keeps the old path, and `COLI_CUDA_P2P=0` sends the copies through
the host.

Measured on 2x L4 (23 GB each) with UD-Q4_K_XL, the first card's experts capped by `COLI_VK_TIER_GB`,
256 tokens of an essay, greedy:

| | decode, tok/s |
|---|---|
| one card, every expert on it | 29.2 |
| one card, 8 GB of experts (the rest on the CPU) | 13.4 |
| one card, 13 GB of experts | 16.3 |
| two cards, 8 GB on the first, before | 17.7 |
| two cards, 13 GB on the first, before | 18.6 |
| two cards, 8 GB on the first | 26.3-26.8 |
| two cards, 13 GB on the first | 26.0 |

- **Same text.** The two-card answers are the one-card-with-every-expert answer, byte for byte.
- **A long prompt.** A 3,500-token prompt (`COLI_CUDA_CHAIN_ROWS=2048` on both) gives its first token in
  9.2 s on two cards, against 29.9 s before and 7.8 s on one card with every expert. The text is the
  same as one card's.
- **Other settings.** 128 tokens of the essay through the host: 18.3 tok/s with `COLI_CUDA_P2P=0`, and
  13.4 tok/s with `COLI_CUDA_CHAIN_PEER=0`.

The drafter (`INK2_MTP=1`, the container's `mtp/`) counts its target layers over the passes
(5, 23, 41 and 48 of 48). Its drafts are good: on a code prompt it kept 60 of 68 with one draft
a step and 86 of 126 with three (3.05 tokens a verify), with the same text as without it. But a
verify of n rows costs nearly n decode steps here too, so the CLI (CUDA, 128 tokens) decoded the
code at 20.95 tok/s without it, 20.36 with one draft and 18.24 with three, and a paragraph of
prose at 19.49, 14.93 and 10.73; there the text took another word at a near tie after 686
characters ("the human eye is less sensitive" for "our eyes are less sensitive"), as the
Small's verify can on a GPU. It stays off.

Validation: `c/tools/make_tiny_inkling2_loop.py` builds a random Inkling2LoopForCausalLM
(transformers' pull request 51050: twelve layers in blocks of three, the loop over layers 3-8
for three passes with a global layer inside it, every gate and query drawn at random) and its
oracle; the engine reproduces it token for token on the CPU, on CUDA and on Vulkan's tier and
chain, plain and through the converter (`inkling2-loop-oracle` in CI,
`tests/vulkan_engines.sh inkling2`). `tests/test_gguf_import.py` writes a tiny Mini as unsloth's
files lay it out and reads it back as the checkpoint it came from, tokens and logits, and checks
that one pass instead of three answers otherwise; the same model in the `inkling2_loop` layout
gives the same config and, bit for bit, the same logits.

## Modes

| Invocation | What it does |
|---|---|
| `-p "text" [-n N]` | streaming greedy generation (stops at eos or N tokens) |
| `--chat -p "text"` | wraps the prompt in Inkling's chat template (role tokens + `<\|content_text\|>`, `<\|message_model\|>` as the generation prompt). Instruct models fed raw text are out of distribution and answer badly. `THINK=<0..1>` raises the reasoning effort (default 0) |
| `-f prompts.txt [-n N]` | one prompt per line (`#` comments skipped), single model load, state reset between prompts — the cache-warming workflow below |
| `--audio file.dmel [-p "text"]` | spoken input: raw u8 DMel frames `[n_frames, 80]`, one `<\|audio\|>` position per frame (implies `--chat`) |
| `[cap] [bits] [ref.json]` | token-exact oracle harness against a `tools/make_tiny_inkling.py` fixture (CI-style validation; `tools/make_tiny_inkling_audio.py` for the audio path) |

`coli chat` / `coli serve` / `coli web` render the same template through the
gateway, so there is nothing to pass there.

## Audio input (DMel)

Inkling hears through discretized log-mel frames ("DMel"): 80 mel bands per
50 ms of audio, each quantized to 16 levels. Its audio "tower" is one
embedding table plus one norm — a frame's embedding is the RMSNorm of a sum
of 80 table rows, swapped in at that frame's `<|audio|>` position. No
Whisper-style encoder, no extra runtime: with the two audio tensors present
the engine takes spoken input at full precision, and without them it is the
same text-only engine as before.

Two ways to get the tensors:

- **Converting yourself:** add `--keep-audio` to `convert_inkling_int4.py`.
  It passes `model.audio.*` through (~10 MB bf16 on Inkling-Small).
- **Already have a text-only container?** The two tensors can be pulled out
  of the original checkpoint's shards with HTTP range requests — ~10 MB
  moved instead of re-downloading the full bf16 checkpoint — and written as
  an `audio.safetensors` sidecar next to the snapshot. The engine indexes
  every `*.safetensors` in the directory, so it just gets picked up:

```python
import json, struct, urllib.request

REPO = "https://huggingface.co/thinkingmachines/Inkling-Small/resolve/main"
NAMES = ["model.audio.encoder.weight", "model.audio.final_norm.weight"]

def rng(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req).read()

index = json.loads(urllib.request.urlopen(f"{REPO}/model.safetensors.index.json").read())
header, blobs, off = {}, [], 0
for name in NAMES:
    url = f"{REPO}/{index['weight_map'][name]}"
    n = struct.unpack("<Q", rng(url, 0, 7))[0]
    info = json.loads(rng(url, 8, 7 + n))[name]
    a, b = info["data_offsets"]
    raw = rng(url, 8 + n + a, 8 + n + b - 1)
    header[name] = {"dtype": info["dtype"], "shape": info["shape"],
                    "data_offsets": [off, off + len(raw)]}
    blobs.append(raw)
    off += len(raw)
hdr = json.dumps(header).encode()
with open("audio.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hdr)) + hdr + b"".join(blobs))
```

Input format: mono 16 kHz. Through the gateway, send a WAV (PCM16 or
float32) as an OpenAI `input_audio` content part — the gateway computes the
DMel frames itself (numpy needed for that path only). Through the CLI, pass
pre-encoded frames as raw bytes with `--audio`. Note that audio inflates the
prompt: ~5 s of speech is ~100 positions, so prefill speed counts double for
spoken turns.

```sh
curl localhost:8000/v1/chat/completions -d '{
  "model": "inkling-colibri",
  "messages": [{"role": "user", "content": [
    {"type": "input_audio", "input_audio": {"data": "<base64 wav>", "format": "wav"}}
  ]}]
}'
```

## Every prompt kept: the prefix store

The sliding layers' rings and every layer's short convolutions cannot be wound back, so a slot
resumes only from the end of what it holds (or a pin, whose global rows must still be in the slot):
an agent's new conversation on the same system prompt read its whole prompt again, and so did a
conversation back after another took the slot. `prefix_store.h` keeps every prompt read, as qwen36
does ([qwen36.md](qwen36.md#the-prefix-store)): the global layers' K/V rows in blocks of 256 tokens
named by their tokens, shared by every prompt that starts with them, and checkpoints of the rest
(the sliding layers' rings, every layer's four convolution banks) where a prompt's messages start
(`<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|message_tool|>`) and where a turn
ends. A request takes the deepest checkpoint its prompt starts with when it reaches further than
the slot. `COLI_PREFIX_STORE=0` or `COLI_KV_PREFIX=0` turns it off; not for audio, a pin or a
read-out. `tests/test_inkling_prefix_store.py` holds every request that took the store to a fresh
engine reading the same prompt with the store off, each step's top five logits to the last digit;
`INK_PS_BACKEND=vulkan` the same on the dense chain. The 975B checkpoint has not run it here.

## Expert cache size

`cap` (first positional argument, or `--cap` through `coli`) is how many experts each
layer keeps in RAM. Each slot is ~28 MB on the 975B, so `cap × n_layers × 28 MB` has to
fit next to the resident dense set — with the int4 dense container on a 25 GB host that
means `cap` around 2.

Small values are **correct** but slow: the engine processes the routed experts in rounds
of `cap` and accumulates, so an expert evicted mid-token is re-read rather than silently
replaced by the wrong one. (It used to be silently replaced: acquiring all `S×topk`
slots up front meant a full cache evicted slots that were already handed out for the
current token, and the model computed with whatever landed in them. A prefill of 18
tokens at `topk=6` needs up to 108 distinct experts per layer, so anything below that
produced incoherent output with no error message.)

## Cache warming (same idea as glm's `.coli_usage`)

Expert selections are counted per `(layer, expert)` and written to
`SNAP/.coli_usage` after each generation run. On startup the top `PIN_N`
experts per layer are pinned (non-evictable, loaded in one parallel burst).
Counts **accumulate across runs**, so the ranking converges toward your real
workload — pins trained on a single prompt overfit badly (see the benchmark
table), which is why a diverse warmup matters:

```sh
SNAP=~/Models/inkling_i4 ./c/inkling -f warmup_prompts.txt -n 32
```

| Env | Effect |
|---|---|
| `PIN=off` | disable warming entirely: no seeding, no pins, no history rewrite |
| `PIN=<path>` | alternate history file |
| `PIN_N=<n>` | pins per layer (default `cap/2`; 0 = seed ranking only) |
| `USAGE_SAVE=0` | don't rewrite the history (benchmark runs) |
| `NOGPU=1` / `GPU_DEV=<n>` | disable CUDA / select device |
| `IDOT=0` | byte-exact scalar int kernels (debugging) |
| `INK_SHARED_BATCH=0` | disable shared-expert prefill batching for a controlled A/B; positive values cap rows per chunk. The default uses up to 64 MiB of bounded scratch and never changes decode (`S=1`) |
| `TOPP=<p>` | adaptive routing: keep routed experts up to cumulative weight `p`, drop the tail. **Trims the routing** — fewer experts read per token (the lever that matters on a disk-bound host), but a different computation from the declared top-k. Off by default; the run reports `[topp] … N/M routed used (X% trimmed)` so the trade is measurable. Same semantics as `TOPP` in `colibri.c` and `K3_TOPP` in `kimi_k3.c` |
| First positional arg | expert-cache cap per layer (`0` = auto-size from free RAM) |

## Vulkan: the routed experts on the GPU

`make -C c inkling VK=1`, then `COLI_VULKAN=1`: the routed experts go to the shared
Vulkan expert tier ([vulkan.md](vulkan.md#inkling-and-olmoe)), a cache of experts on
the device that fills at startup from the history the cache warming above keeps
(`SNAP/.coli_usage`, or `PIN=<path>`; the `ref.json` oracle reads none) and adapts
while you chat. Every MoE layer sends the resident experts' (token, rank) pairs to the
device as one batch while the CPU computes the rest and the shared experts, then adds
every rank in routing order, so the sum's order does not depend on what was resident.

- The experts go over as the cache holds them, nothing requantized: the int4
  container (packed nibbles, one scale per row), the int8 container, the runtime
  quantization (`bits` 2 to 8) and f32 (`bits=0`). The fused `gate_up` tensor is
  read as two matrices, gate from row 0 and up from row I.
- The dense matrices (attention, dense MLP, shared experts, lm_head) go to the
  device in their RAM form, the `dense-int4g64/` container's int8 and int4-g64
  included, except on a GPU that shares the CPU's RAM while the tier is on: there
  they stay on the CPU unless `COLI_VK_DENSE=1`.
- With the CUDA backend (`CUDA=1` and a device) or Metal on, the Vulkan tier stays
  off: the other backend wins.
- One line per run and serve turn, `[VK] tier inkling run: device N of M routed
  experts ...`; the chat's expert map shows a device-resident expert as tier 2.
  The knobs are `COLI_VK_TIER*` in [ENVIRONMENT.md](ENVIRONMENT.md#vulkan-any-gpu-with-a-vulkan-12-driver).

Status: correct, not yet measured for speed. CI checks the tiny fixture on Lavapipe in
every expert format above, under eviction, with a warm start and through serve, and
again under ASan and UBSan; the 975B has not run on it.

## Performance (975B, Ryzen 9 7900 / 24t, 187 GB DDR5, RTX A6000, NVMe)

24-token greedy decode, 5-token prompt, commit-tagged runs, single run each.
"Trained" = usage history built from the same prompt; "novel" = never-seen prompt.

| Configuration | Prefill | Decode | Cache hit |
|---|---|---|---|
| Stage A (plain LRU, serial I/O, CPU) | 150.2 s | 0.06 tok/s | ~0% |
| + packed-int4 cache, parallel fills, pins (CPU) | 21.1 s | 0.25 tok/s | 81.5% |
| + CUDA resident tier (A6000) | 18.4 s | 0.32 tok/s | 83.6% |
| + deep pins, trained prompt (`PIN_N=64`) | 1.9 s | 2.51 tok/s | 100.0% |
| deep pins, novel prompt (overfit pins) | 33.8 s | 0.17 tok/s | 79.8% |
| **steady state: 11-prompt diverse history, default pins, novel prompt** ¹ | **35.4 s** | **0.25 tok/s** | **82.2%** |

¹ 48-token generation, 13-token prompt. With only a small warmup corpus the
ranking is barely ahead of plain LRU; hit rate (and therefore decode speed)
grows toward the trained-prompt number as real-use history accumulates.

Phase profile at high hit rates: ~90% CPU expert matmul — the next lever is
expert compute on the GPU, not more I/O work.

## Validation

Every mode is token-exact against HF transformers on a tiny random-init oracle
(`c/tools/make_tiny_inkling.py`): f32, int4-container (VNNI and `IDOT=0`
scalar), bf16 residents on CPU, and bf16 residents through the CUDA kernel.
The tokenizer (o200k family, auto-detected by `tok.h`) encodes 357/357 test
strings identically to HF `tokenizers`. The converter round-trips a fabricated
TML-layout checkpoint back through the engine exactly (`--selftest-e2e`).
