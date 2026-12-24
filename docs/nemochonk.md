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
from a checkpoint kept at that prompt's end. Anything else starts from zero.

## On the card

`CUDA=1` puts the dense part (3.8 GB) and as many experts as fit on the card. At start the
experts of the usage history are loaded (the warm start). A step's missing experts are copied
over the bus or computed on the CPU, the share set from the link measured at start
(`NC_GPU_SHARE`). The picks of a MoE block are made before its mixer, so its missing experts
load during it.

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
capability 8.0 and newer. To build them, with the CUDA toolkit and MSVC as in
[windows.md](windows.md#nvidia-gpu-optional-via-runtime-dll):

```
make -C c nemochonk.exe CUDA_DLL=1
make -C c nemochonk-cuda-dll CUDA_ARCH=portable   (a shell with vcvars64)
```

and copy `cudart64_12.dll` from the toolkit's `bin` folder beside them. The library has no
OpenMP, as `coli_cuda.dll`: the experts it stages for the card are copied on one thread. A
library that is there but does not load is named with what it needs.

## Not yet

- No Vulkan or Metal path.
- The MTP head runs on the card (`NC_MTP=1`) and gives the same text, but it was not faster on
  the machines measured, so it is off.

The engine's variables are in [ENVIRONMENT.md](ENVIRONMENT.md#nemochonk-engine-nemochonk).
