# NemoChonk-Nano (Mistral 5 Nano)

Mistral's NemoChonk-Nano-95B-A7B-Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95B
parameters, about 7B active a token) runs on `nemochonk`, an engine of its own. It reads a
container made once from the release by `tools/convert_nemochonk_int4.py` (60 GB -> 51 GB).

## The model

40 mixer blocks over a residual of 3072, a vocabulary of 262,144, contexts to 1,048,576 tokens.

- **Mixers.** 32 Gated DeltaProduct blocks (24 heads, keys of 128, values of 64, three
  Householder steps a token, a conv of 4 on q, k and v) and 8 attention blocks (16 query heads
  over one KV head of 256, no position embedding). The attention is sparse past 2048 keys: a
  DSA indexer (4 heads of 128 on fp8) picks the 2048 keys each query reads.
- **MLPs.** 28 MoE layers route each token to 10 of 512 experts. An expert works in a latent of
  768 (a norm, then up to 4096 with `squared_relu`, clamped by tanh, then down), and a shortcut
  expert reads the block's input, not its mixer's output. The other layers are dense MLPs.
- **Residual.** Three residual streams; each block reads them through learned logits and writes
  back with a retention.
- **Heads.** An output head of 262,144 x 3072, and an MTP block for drafts (one layer, its own
  512 experts).

### Mistral 5 Flash

`mistralai/NemoChonk-Flash-422B-A24B-Preview` is the same architecture, larger: 52 mixer blocks over a residual of
5632 (40 Gated DeltaProduct of 40 heads, 12 attention of 32), 36 MoE layers of 512 experts in a latent of 1536. The engine reads from `params.json` the
two things its release does differently: the router's bias is added to the logits, not to the sigmoid scores
(`moe.router_bias_space` `"logit"`), and the recurrence's log decay can have a lower bound (`gdp.decay.lower_bound`).
Its MTP head has another shape (no shortcut expert) and is not run. The converted experts are 216 GB.

## The container

| tensors | as stored | the engine |
|---|---|---|
| routed experts | MXFP4 as released (codes and e8m0 scales) | as they are |
| dense matrices | int4, groups of 64 (from the release's e4m3 blocks) | int8 inputs on tensor cores |
| output head | int8 by rows | screened by a 4-bit copy, the best rows exact |
| embedding, norms, router, small tensors | as released (BF16) | f32 |

```
python3 tools/convert_nemochonk_int4.py --indir <the release> --outdir <container>
```

The converter copies `params.json`, turns `tekken.json` into `tokenizer.json`, and writes the
`config.json` that `coli` reads to recognise the family (`--config-only <container>` adds it to
a container made before it did). The vision tower goes into `mmproj.gguf` (3.4 GB, BF16), with
`preprocessor_config.json`; `--vision-only` writes just those into a container made before.

## Running it

```
make -C c nemochonk CUDA=1      # Linux with an NVIDIA card; without CUDA=1 the CPU build
coli serve --model <container>  # or coli chat / coli web
```

The gateway renders the conversation as the release's chat template, byte for byte
(`render_chat_nemochonk`, checked by `tests/test_nemochonk_chat.py`): the reasoning effort in its
`[MODEL_SETTINGS]` block (`reasoning_effort` low, high or max; high by default), the reasoning
in `[THINK]` as `reasoning_content`, tool calls as `[TOOL_CALLS]name[ARGS]{json}`.

Pictures (one a request, `image_url` parts) are prepared as the release's processor does
(`tools/nemochonk_image.py`: the longest side to 1540 pixels at most, each side to a multiple of
28, OpenCV's INTER_AREA resize), at most `NC_MAX_IMAGE_TOKENS` merged tokens (256). The engine
loads the tower at the first picture. With `CUDA=1` its products and its attention run on the
card, each matrix uploaded for its products and every buffer freed after the picture, so nothing
of it stays beside the model (a picture of 960 patches: 1.6 s on the RTX PRO 4000, 1.1 s on the
GB10, against 10.5 s on the i5-13500's CPU). Its rows are kept by the picture's pixels, so the
next turn of the conversation does not run it again and goes on from the state.

The engine keeps the conversation's state between requests. A request that goes on from what
the engine read goes on from there; one that re-sends the last prompt with more turns goes on
from a checkpoint kept at that prompt's end. Anything else goes on from what the prefix store has
of it, or starts from zero. `COLI_KV_PREFIX=0` reads every prompt whole.

### Every prompt kept: the prefix store

The GDP blocks carry a recurrence that cannot be wound back, and the engine serves one conversation
at a time. A new conversation on the same system prompt and tools read its whole prompt again; so did
a conversation back after another took the slot. `prefix_store.h` keeps the prompts read, as the other
engines do ([qwen36.md](qwen36.md#the-prefix-store)): the attention blocks' K/V rows and indexer keys in
blocks of 256 tokens named by their tokens, shared by every prompt that starts with them, and
checkpoints of the GDP blocks' states and conv histories. A checkpoint is kept where a prompt's
messages start (`[INST]`) and, once another conversation takes the slot, where the one that leaves
stood and where its last prompt ended (a client that sends the reply back without its reasoning parts
there). A request takes the deepest checkpoint its prompt starts with when it reaches further than the
slot. A picture's prompt neither keeps nor takes anything.

With the K/V on the card, the rows go straight between the card and the store's blocks, in the card's
format (f16 K/V, fp8 keys: 9.2 KB a token over the 8 attention blocks; 20.5 KB in f32 on the CPU). A
checkpoint's state is 32 MB. `COLI_PREFIX_STORE_MB` sets the budget (40% of the RAM free above 2.5 GiB
once the model is loaded, up to 8 GiB, off under 1 GiB), `COLI_PREFIX_STORE=0` turns it off,
`COLI_PREFIX_LOG=1` says what each request took.

Mistral 5 Nano on an RTX 4070 12 GB with 27 GB of RAM: a new question on a 4200-token system prompt already
read gives its first token in 2.5 s instead of 21.5, and a conversation back after another took the slot in
2.0 s instead of 17.4 ([the measurements](experiments/nemochonk-prefix-store-2026-12-23.md)).

`tests/test_nemochonk_prefix_store.py` holds every request that took the store to a fresh engine reading
the same prompt, each step's top five logits to the last digit on the CPU, on a random model in the
engine's container. `NC_TEST_CUDA=1` runs it on the card, `NC_TEST_METAL=1` on an Apple GPU: three conversations taking turns on the slot
each give, to the last digit, what they give on an engine of their own. Leaving out the GDP state or
the indexer's keys makes it fail.

## On the card

`CUDA=1` puts the dense part (3.8 GB) and as many experts as fit on the card. At start the
experts of the usage history are loaded (the warm start). A step's missing experts are copied
over the bus or computed on the CPU, the share set from the link measured at start
(`NC_GPU_SHARE`). The picks of a MoE block are made before its mixer, so its missing experts
load during it. An expert that neither the card nor the page cache holds is asked of the OS whole as soon
as it is picked, a step's missing ones side by side (`NC_ADVISE`), not read from the mapping a fault at a
time. This is on only when the shards are more than 85% of the RAM: when the page cache holds them all, the calls only cost.

When every expert fits on the card, a table on the card says where each one is. The step then
runs without waiting on the host, captured as CUDA graphs between attention blocks.

The prompt runs in chunks of 512 tokens. Its experts are streamed through a ring of slots, and
the attention runs on f16 tensor cores. The DSA indexer's logits run on fp8 tensor cores
(compute 8.9 and newer: RTX 40, RTX 50 and RTX PRO Blackwell, GB10). On older cards each
tensor-core instruction the card lacks (ldmatrix below sm_75, the f16 and s8 products below sm_80,
the e4m3 product below sm_89) is built as the shuffle version `nemochonk_mma.cuh` gives AMD; a
V100 (sm_70) runs the engine that way.

Measured, greedy:

| machine | decode | prompt |
|---|---|---|
| RTX PRO 4000 Blackwell 24 GB, 62 GB RAM (42% of the experts on the card) | 61-70 tok/s in chat, about 60 after 16k tokens | 4k tokens in 3.1 s, 32k in 19 s |
| GB10 (DGX Spark), every expert resident | 54-56 tok/s in chat, 52 after 64k tokens | 1,048,574 tokens in 1349 s |
| i5-13500, CPU only | 8-9 tok/s | |

## AMD (HIP)

`make -C c nemochonk HIP=1 HIP_ARCH=gfx1031` builds the same kernels with hipcc. The tensor-core
instructions of the CUDA path are done by warp shuffles there (`nemochonk_mma.cuh`, checked against
the real instructions and the CPU by `make -C c nc-mma-check` on an NVIDIA card); the int8 dots are
the RDNA dot instructions. On Windows the engine (MSYS2) loads them from `nemochonk_hip.dll`,
built by the HIP SDK's hipcc:

```
make -C c nemochonk HIP_DLL=1
make -C c nemochonk-hip-dll HIP_DLL=1 HIP_SDK_ROOT=<sdk> HIP_ARCH=gfx1031   (a shell with vcvars64)
```

`COLI_HIP_RUNTIME_DIR` names the folder of the `amdhip64_7.dll` it binds. On an RX 6700 XT
(16 GB of RAM, so the experts come from the SSD) the first tokens are the CPU's, and `coli serve`
answers pictures there as well (the tower's products on the card).

## NVIDIA on Windows

The release's `colibri-<version>-windows-x86_64-cuda.zip` has `nemochonk.exe` with
`nemochonk_cuda.dll`, the same kernels built by nvcc with MSVC as a library the engine loads at
start (a MinGW engine cannot link nvcc's objects, as for the other engines' `coli_cuda.dll`), and
the CUDA runtime beside them; `coli.cmd setup` then picks CUDA for an NVIDIA card of compute
capability 7.5 and newer. To build them, with the CUDA toolkit and MSVC as in
[windows.md](windows.md#nvidia-gpu-optional-via-runtime-dll):

```
make -C c nemochonk.exe CUDA_DLL=1
make -C c nemochonk-cuda-dll CUDA_ARCH=portable   (a shell with vcvars64)
```

and copy `cudart64_12.dll` from the toolkit's `bin` folder beside them. The library has no
OpenMP, as `coli_cuda.dll`: the experts it stages for the card are copied on one thread. A
library that is there but does not load is named with what it needs.

## On a Mac

The release's macOS engine package carries `libnemochonk_metal.dylib` beside `nemochonk` (built with
`NC_GPU_DLL=1`, as `make nemochonk NC_GPU_DLL=1 && make libnemochonk_metal.dylib` does): served, the
engine runs the decode and the prompt on the Apple GPU, the experts read in place from the container's
mapping. `COLI_METAL=0` keeps the CPU, and so does a Mac whose GPU the library cannot open.

Only the engine's own container (the Mistral release converted with `tools/convert_nemochonk_int4.py`): the
library's kernels read its MXFP4 experts, not a GGUF's ggml rows, so a GGUF runs on the CPU there, with
one line saying so. Measured on a Mac VM (Apple M6 Virtual, 12 vCPU, 24 GB, the experts read from the
disk): 24 tokens after a short prompt at 19.7 tok/s on the GPU, 3.5 on its CPU; 15-19 tok/s with a warm
cache in chat.

## Not yet

- No Vulkan path; on a Mac, no Metal path for a GGUF.
- The MTP head runs on the card (`NC_MTP=1`) and gives the same text, but it was not faster on
  the machines measured, so it is off.

The engine's variables are in [ENVIRONMENT.md](ENVIRONMENT.md#nemochonk-engine-nemochonk).
