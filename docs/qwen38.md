# Qwen3.8-Flash-Next on colibri

`c/qwen38.c` runs the language model in
[`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)
directly from the official safetensors shards. No conversion or second copy of
the weights is required. The engine supports text and images through the
checkpoint's vision encoder; see **Vision** below. The checkpoint's MTP layer
drafts tokens for speculative decoding, on by default (`Q38_MTP=0` turns it off); see
[Speculative decoding with the MTP head](#speculative-decoding-with-the-mtp-head).

The upstream language model has 125B ordinary parameters with 6B activated,
plus a 51B hashed n-gram embedding. It has 48 layers arranged as 12 repetitions
of three Gated DeltaNet layers and one Qwen Sparse Attention layer. Every layer
uses a four-branch gated residual and a 512-expert top-10 MoE plus one shared
expert.

## Qwen4-35B-A3B

The same engine runs [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): 35B parameters with 3B
active, 40 layers (three Gated DeltaNet layers and one Qwen Sparse Attention layer, ten times), 256 routed
experts of which 8 a token plus a shared one, a 20B n-gram embedding read a few rows a token, a vision tower
and an MTP head. It reads three forms of it as they are published:

- **unsloth's GGUFs** ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)),
  from UD-IQ1_M to Q8_0. Every build's second file is the n-gram table (IQ4_NL up to UD-Q4_K_XL); the
  tower is `mmproj-F16.gguf`, found next to the model by the import.
- **ISTA-DASLab's GSQ-RCO GGUFs**
  ([ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)):
  IQ2_S, Q2_K_XL, IQ3_XXS and IQ3_S, a quantization type chosen for every tensor (the experts from IQ1_S
  to IQ3_S, the dense tensors from IQ4_XS to Q8_0). The repository ships the n-gram table once for every
  build, in `ngram/` at BF16 or Q8_0, and `coli import` links it under the build's second file name (the
  BF16 one when both are there); the tower is `mmproj-Qwen4-35B-A3B-BF16.gguf`.
- **The official FP8 checkpoint** ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8))
  from its safetensors, the tokenizer from its `tokenizer-compat/` folder.

```bash
./coli import Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out qwen4.colibri
./coli serve --model qwen4.colibri
```

The setup downloads two of them by name: `--model qwen4-35b` (unsloth's UD-Q4_K_XL, 37 GB with the n-gram
table and the tower) and `--model qwen4-35b-iq3` (ISTA-DASLab's IQ3_XXS with the n-gram table at Q8_0,
38 GB, 14 GB of it the weights a card holds, against UD-Q4_K_XL's 24). Qwen4's chat template is the gateway's own, byte
for byte the checkpoint's, with `reasoning_effort` from `off` to `xhigh`; tool calls are its XML.

Measured on machine D of the README (RTX PRO 4000 Blackwell 24 GB, i5-13500, 62 GB), decode tok/s:

| | UD-Q4_K_XL | GSQ-RCO IQ3_XXS | official FP8 |
|---|---|---|---|
| CUDA chain, the card as it comes | 78-106 | 105-132 (IQ2_S: 118-140) | 17-61 |
| CUDA with RadixArk's DFlash2 drafter (`COLI_DFLASH`) | 72-133 | | |
| CUDA, `--vram 8`, 131072 positions | 29-39 | | |
| Vulkan | 61-65 | 79-80 | |
| CPU | 9.6-13 | | 7.1-10.8 |

ISTA-DASLab's builds hold their weights whole on the 24 GB card, which is why they decode faster than
UD-Q4_K_XL there; a first request with Vulkan fills the card with the experts and runs slower. A chat of ten
turns at 131072 positions with `--vram 8` kept the chain on the card at 30-50 tok/s. The
DFlash2 drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2))
accepted 1.73 tokens a forward against the MTP head's 1.59 (3.54 against 2.06 on code).

Measured on machine E of the README (an i5-10500H laptop, 32 GB DDR4, a GTX 1650 with 4 GB), UD-Q4_K_XL
through `coli serve`, temperature 0, thinking off per request, 200-token answers, warm page cache,
decode tok/s:

| | UD-Q4_K_XL |
|---|---|
| CPU | 9.1-11.1 |
| Vulkan, the dense chain on the card | 10.2-11.7 |

On the CPU the server was answering 35.5 s after launch, 4.38 GB resident as loaded and a 22.6 GB peak
with the expert cache full. With Vulkan the card held the whole dense chain (2.01 GiB) and a tier of
175 experts (489 MiB), 3,568 MiB of its 4 GiB in all, with 4,780 more experts in a 9.5 GiB host pool the
device reads over PCIe; the peak was 21.3 GB. The card did not raise the warm speed; it removed the
dips: on the CPU two answers fell to 3.6 and 4.4 tok/s when their experts missed the cache and came
from the disk, and no measured answer with the card fell below 7.97. Thinking was turned off per
request (`chat_template_kwargs: {"enable_thinking": false}`): served with `--no-think` alone the model
still reasoned through the API, the 200 tokens went to `reasoning_content` and `content` came back
empty. It answers in Spanish correctly and fluently, which the checkpoint's card does not claim.

**The official FP8 with our int4-g64 experts.** `tools/convert_qwen38_experts_int4.py` converts Qwen4's FP8
checkpoint as it does Qwen3.8's ([below](#routed-experts-as-int4-g64)): on machine D it wrote the 10,240
experts in 232 s, 16.9 GiB (1.69 MiB an expert against 3.00 MiB in FP8), with a relative L2 error of 11-13%
per matrix and 17.4% for the worst one. Teacher-forced over four 512-token chunks of the repository's docs
(8 prompt tokens, 504 scored) the int4 experts cost +0.023 nats a token on the CPU, 2.0869 against 2.0636
(one chunk lower, three higher); on the CUDA tier the int4 run scores 2.0700. Decode tok/s, the same four
prompts and the same binary for both columns:

| | official FP8 | official FP8, int4-g64 experts |
|---|---|---|
| CUDA chain, the card as it comes | 16.6-43.8 | 69.8-76.7 |
| CUDA, `--vram 8` (2.75 GB of it for the experts), no host pool (`COLI_CUDA_CHAIN_POOL=0`) | 15.0-24.2 | 15.2-19.8 |
| Vulkan | 23.7-26.5 | 68.3-77.0 |
| Vulkan, an 8 GiB expert tier (`COLI_VK_TIER_GB=8`) | 21.7-24.8 | 59.1-67.5 |
| CPU | 8.2-10.8 | 11.0-14.8 |

The int4 experts all but fit the 24 GB card (9,619 of 10,240 on the CUDA tier, every one on Vulkan's), the
FP8 ones do not. Before, the CUDA tier took FP8 experts only and ran the int4 ones on the CPU under
`COLI_CUDA=1` (10.9-14.3 tok/s). The experts the card leaves go to the CUDA chain's host pool
([the sidecar on the CUDA tier](#the-int4-g64-sidecar-on-the-cuda-tier)); a build with both backends still hands
the sidecar to Vulkan by default.

A long window takes the card's room from the experts, and a full one costs the attention more. With 262,144
positions the chain's mirrors take 10.77 GiB, the card holds 5,283 of the experts and the host pool the other
4,957 (8.2 GiB of page-locked RAM). Decode tok/s by the tokens already in the window, one request each,
256-token answers:

| tokens in the window | 983 | 32,364 | 65,343 | 129,240 | 203,963 |
|---|---|---|---|---|---|
| decode tok/s | 80.8 | 69.4 | 63.9 | 57.0 | 49.2 |

**Pictures** run on the card as Qwen3.6's do: the tower's blocks on the CUDA card
(`COLI_CUDA_VISION=0` keeps them on the CPU) and the CUDA and Vulkan chains turn a picture's rows by
their 3D positions (interleaved M-RoPE), so the prompt and the answer stay on the card; the MTP head and
the drafter draft none for a picture. On machine D a 448 x 448 picture's first token comes in 0.6 s,
a 1280 x 960 one's in 1.9 s, and the answer at the text's speed. An IMAGE frame takes up to 1 GiB of patches (the
processor's window goes to 16.7 megapixels); with Vulkan the tower runs on the CPU.

## Apple GPU (Metal)

On Apple Silicon a `METAL=1` build (`make -C c qwen38 METAL=1`; the setup builds it so) runs a
prompt's heavy work on the GPU, reading the GGUF's blocks in place in unified memory
(`c/qwen38_metal.m`, kernels in `c/metal/qwen38.metal`, mostly qwen36.metal's): the products of
the dense matrices and of the routed experts (a layer's experts in one command buffer: each of
its three matrices one dispatch over every expert's tiles of 32 rows, the weights reached through
their GPU addresses and decoded 16 at a time into threadgroup memory, the SwiGLU fused into the up
product; `Q38_METAL_MOE_OLD=1` dispatches each expert's products on their own; the dense
products of more than 8 rows run on the same kernel, `Q38_METAL_MM_OLD=1` keeping the older one), the shared expert (gate, up and SwiGLU, down in
one command buffer), each hyper-connection read (the streams' norms, its three products and
the streams' gated mean in one command buffer), a DeltaNet layer whole (its projections, conv, norms, gates, recurrence
and gated norm in one command buffer; `Q38_METAL_DNL=0` keeps only its products and recurrence
there) and the QSA attention over the selected positions. `COLI_METAL=0` keeps the CPU for all of it.

Decode (1 to 8 rows: a token, an MTP verify, the MTP head's drafts) runs its layers on the GPU too
(`q38_metal_decode`; `Q38_METAL_DEC=0` keeps the CPU's layer loop). A layer is encoded in one
command buffer up to the router (the PLE's products, the hyper-connection reads and writes, the
DeltaNet layer whole with its MTP snapshots in place, or the attention's projections, the
shared expert, the router's logits); the CPU then picks the experts, loads the ones not in RAM, and
a second command buffer runs the experts (one dispatch a matrix over every expert, rows gathered),
their weighted sum and the hyper-connection write. An attention layer syncs once more: the CPU
writes the KV rows and runs QSA's index selection, the attention itself (split over chunks of 64
selected positions, each K and V row read once for the query heads that share it, then merged)
and the o projection go to the GPU. The DeltaNet states, conv rings and KV caches are read and
written in place (no-copy views). The products of so few rows use a multi-row kernel that decodes
each block once for all the rows (`Q38_METAL_DEC_NS` sets the SIMD groups a row for narrow
outputs). The lm_head and the MTP draft's scoring were already on the GPU. `make -C c test-qwen38-metal METAL=1` checks
each of these operations against the CPU-side reference on random data at the model's shapes (no
model needed): the products at 1 to 8 rows in every type, the hyper-connection read and write, the
shared and routed experts and their sum, DeltaNet with its snapshots (bit-exact) and the attention.
With Metal on, prompt chunks are 2048 rows (`Q38_PREFILL_BATCH_ROWS`, workspace
`Q38_PREFILL_WORKSPACE_MIB=1536`) instead of 32, so each expert meets its rows together;
a chunk's routed experts go to the GPU in groups of 32 (`Q38_METAL_PIPE_GROUP`; half the cache
when it holds fewer than two groups), each group's
cache misses read from disk while the GPU computes the group before (`Q38_METAL_PIPE=0`: every
read first, then one GPU run). Qwen4-35B-A3B IQ4_XS on an M2 Max 32 GB, a 2062-token prompt at
a cap of 169: 11.0 s to the first token before, 9.8 s with the overlap, 9.0 s with 2048-row
chunks; the same tokens out. Reading the misses in place from an mmap of the GGUF instead was
slower (15 s: the GPU faulting the file's pages in). A DeltaNet layer and the two hyper-connection
reads around it in one command buffer (one where there were three, no copies between) gave 0.07 s of
the 9 s: a command buffer costs about 1 ms of waiting past its GPU time, the rest is the kernels' own
time and the experts' reads;
`Q38_METAL_MIN_ROWS` (16) is the smallest chunk sent. Results differ from the CPU's in the order
of float sums (the CPU also rounds activations to int8, the GPU does not). The weights the GPU
reads stay resident (a residency set on the queue, macOS 15): otherwise each command buffer made
them resident again, about 30 ms a layer's experts when memory is short. `Q38_METAL_RESIDENT=0`
turns that off.

`Q38_METAL_AHEAD=1` (0, off): once a layer's routed experts are done, four reader threads read the
next layer's uncached experts into a buffer while the GPU computes, and the GPU reads them there in
place as it reads the cache slots (the same bytes, the same kernels). It reads with a GGUF and
`Q38_METAL_PIPE` on, when a prompt chunk of the layer before used at least three quarters of the
experts (with fewer, the layer leaves too many of the reads unused and the prompt comes slower), for a
layer whose cache holds at least two experts but not all of them, and whose experts' types the GPU
reads; not for the layers the Vulkan tier takes nor the one after them, nor while the routed experts'
input statistics are collected, nor for the first layer of a forward, which no layer before asks for
(each segment of a served prompt is a forward). The buffer, one a process at the largest layer's
size, is outside `--ram`: 562 MiB for Qwen4-35B-A3B UD-Q4_K_M, so leave it off on an 8 GB Mac; under
the free-RAM floor plus the buffer it stays off, with one line on stderr. The experts it serves do not
enter the cache, so after a long prompt the first tokens find it cold and come a little slower. With
`COLI_TIMERS=1` a command-line run ends with a `[qwen38 read-ahead]` line: the experts read ahead,
and those no route took (the last layer held is not counted).

Measured on an M2 Max (32 GB, Qwen4-35B-A3B UD-Q4_K_XL, 2624-token prompt): first token 107-123 s
on the CPU, 11 s with Metal (20 s before the hyper-connection reads went to the GPU and the
routing, the experts' weighted sum and the remaining row loops of a prompt to the OpenMP team) (the routed experts 2.6 s of it, 7.6 s with a dispatch an expert and
no residency set; DeltaNet 2.1 s, 5.7 s with only its products and recurrence on the GPU);
decode 7-8 tok/s before, about 10 with the lm_head on the GPU and the weights resident, 24-25 with
the layers on the GPU (short prompt; 20 tok/s after 2624 prompt tokens, 22 after 16.5k, against
about 10 on the CPU's layers). What remains a forward (about 75 ms for 2.2 tokens with MTP): the
GPU's work and its syncs (about 50 command buffers, some 0.3 ms each beyond the work), experts read
from disk (10-30 ms, RAM-bound at 32 GB), the draft's lm_head (5 ms). The GPU's sums differ from
the CPU's in order and in int8 activation rounding, so greedy text diverges after some hundred
characters while keeping its quality. (`Q38_METAL_DECODE=1`, an older experiment, sends only
the routed experts of the CPU's layer loop, which was no faster.)
The router can run on the GPU too (`Q38_METAL_ROUTE`, on; `0` keeps the picks on the CPU): a layer
whose 256 experts all sit in its RAM cache (cache/layer of 256, the missing experts read once on the
first step, as long as RAM stays above the cache floor) keeps a table of their matrices' GPU addresses,
and the softmax, the top k (a SIMD group a row, the CPU loop's order and ties), the grouping by expert,
the experts (an indirect dispatch, a tile a distinct expert) and their sum follow the router's product
in the same command buffer. A DeltaNet layer then never waits for the CPU, and a step's command
buffers fall to about one an attention layer. The statistics (the routing history, the hits bitmap)
are replayed from the picks after the step; a layer whose experts do not all fit keeps the CPU's
picks. Measured on the M2 Max (UD-Q4_K_XL, cache 256/layer, short prompt, greedy, the same text
token for token): 26 -> 29 tok/s with the MTP head (7189 -> 1982 command buffers for 400 tokens),
16.5 -> 20.4 without it. A long prompt that brings RAM to the floor reads experts from disk either
way: a build whose experts fit (ISTA-DASLab's IQ3_XXS) keeps every layer on the GPU's picks.
An attention layer's QSA runs on the GPU as well (`Q38_METAL_QSA`, on; `0` keeps it on the CPU between
two command buffers): behind the projections, the K, V and index-key rows are normed, turned and written
to the caches in place (rounded to float16 under `Q38_KV=f16`), the queries and index queries normed and
turned, every context block's pooled index key scored against the rows, each row's budget / ratio best
blocks chosen by a radix select over the scores (ties to the lower block, as the CPU's sort; written in
block order) with the rows past the last whole block, and the attention runs over them. Not with a
picture's 3D positions attached. With the router on the GPU too, a decode step is about four command
buffers. Measured on the M2 Max (UD-Q4_K_XL, cache 256/layer, MTP on, 400 tokens, greedy): 25.4 tok/s
with both on the CPU (9103 command buffers), 29.8 with both on the GPU (627), the same text token for
token; a 2062-token prompt and `Q38_KV=f16` give the CPU's text too. A first step reads the experts
missing for the router before it encodes and makes each layer's new views resident as it goes: left to
the step's single command buffer, 18 GB made resident at once took 20 s.
`Q38_METAL_DN_CHUNK=1` runs the DeltaNet recurrence in its chunked form (chunks of 16 tokens, a
triangular solve each) instead of the token scan: the same values to float rounding, but slower
there (15 against 8 ms for 1024 rows), the scan's 32 heads already filling the GPU.

`Q38_METAL_POLL_US=<us>` (off by default) has the CPU poll for the end of the command buffers it
waits on instead of sleeping in `waitUntilCompleted`, which can return well after a short command
buffer is done: each command buffer signals a shared event as its last command, and a wait checks
the event every `Q38_METAL_POLL_STEP_US` microseconds (25) for up to `<us>`, then falls back to
`waitUntilCompleted`. It costs some CPU time while it polls.

The Metal kernels decode the i-quants of 256-weight blocks too (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
IQ3_S, with the CPU decoder's arithmetic; their grids are compiled into the kernels from `ggml_grids.h`),
so an IQ3_XXS build's experts and matrices run on the GPU rather than on the CPU. On an M2 Max (32 GB), a
short prompt and 300 tokens with the IQ3_XXS build: 12.5–13.7 tok/s before, 22.5 at its plan's cap of 253
experts a layer, 23.8 with routing on the GPU, 26.3 at a cap of 256 (every expert held).

## Download and run

Pin the checkpoint revision so a later upstream update cannot silently change
the local tensor contract:

```sh
hf download Qwen/Qwen3.8-Flash-Next-FP8 \
  --revision bcd9f01ddc9cff2316eb84281bebcd5b058bddce \
  --local-dir ~/Models/Qwen3.8-Flash-Next-FP8

make -C c qwen38
COLI_MODEL=~/Models/Qwen3.8-Flash-Next-FP8 ./c/coli chat
```

`coli serve` and `coli web` use the same gateway path. Qwen3.8 thinks
by default; `reasoning_effort` accepts `low`, `medium`, `high`, and `xhigh`, and
`enable_thinking: false` emits the model's official empty thinking prefix.
Audio and grammar constraints are rejected explicitly. Images are supported;
see **Vision** below.

Tool calling works. Qwen3.8 declares and emits calls in an XML-ish form of
its own rather than the JSON block GLM uses, so it has its own renderer and
its own parser:

```
<tool_call>
<function=NAME>
<parameter=KEY>
VALUE
</parameter>
</function>
</tool_call>
```

Both sides are transcribed from `chat_template.jinja` rather than
paraphrased, because the declaration is what teaches the model the syntax it
must emit: a preamble it has never seen is a different prompt. The whole
rendering is pinned byte for byte against the official template
(`tests/test_qwen38_chat_template.py`, 27 cases across the three reasoning
levels).

One asymmetry worth knowing: the template writes a string argument unquoted,
so a value's original type is not recoverable from the text alone. The parser
reads the declared schema and restores numbers and booleans from it, and
leaves anything the schema did not describe as a string rather than guessing.

The official FP8 repository is about 185.5 GB in decimal units (roughly 173
GiB). The default CPU engine keeps resident BF16 matrices in their native
two-byte representation and selected experts in native block-FP8. Activations
are FP32; BF16 matrices use FP32 accumulation, while native FP8 uses FP32 dot
products within each 128-column block and FP64 accumulation across the scaled
blocks. The bounded per-layer cache therefore spends about one quarter of the
previous memory per FP8 expert. Context state grows by about 54 KiB per token.

## What stays on disk

The 51B-parameter PLE table is never materialized in RAM. For each token the
engine hashes its bigram and trigram history, reads sixteen 160-byte FP8 rows,
and applies the checkpoint's scalar PLE scale. Routed experts are likewise read
on demand: the official per-expert E4M3 gate, up, and down bytes and their
128 x 128 floating-point `weight_scale_inv` blocks remain native in an LRU whose
capacity is the first engine positional argument. The canonical FP8 matmul
decodes values during accumulation rather than materializing three FP32 matrices
per slot. The launcher defaults to one expert slot per layer.

Prompt execution is expert-major in bounded chunks: it routes up to 32 rows,
groups their assignments by expert, and consumes cache-sized parallel load
groups when the complete demand set is larger than the configured LRU. Shared
expert and DeltaNet projections are batched over the same bounded window;
DeltaNet convolution and recurrent updates remain token-causal. The private
chunk workspace is capped at 64 MiB independently of prompt length.

The serve path owns one hybrid prefix slot. When the next prompt begins with
the exact cached token sequence, QSA K/V/index rows are reused in place and the
saved DeltaNet/PLE recurrent state is restored before evaluating only the
extension. An identical prompt also reuses its saved final logits. Mismatched
or shorter prompts reset every hybrid component rather than guessing at cache
identity. Decode and cancellation mutate only live state, not the published
prompt snapshot. The complete configured QSA context bank is allocated once
before the engine publishes `READY`; serve never grows it alongside a still-live
old bank, so the planner's single context-bank reservation is also the peak.

QSA caches the two K/V heads and the indexer's raw key. Complete four-token
blocks are pooled and scored, the best 512 blocks are retained, and a causal
tail of up to three tokens is appended. The main 24-head attention then operates
only on those original tokens. The native model limit is 262,144 tokens;
`Q38_MAXT` defaults to 8,192 and may raise the server limit up to that native
ceiling when the required RAM is available. `coli serve --ctx N` (and `coli
chat --ctx N`) reach the engine as `Q38_MAXT=N`, not as `CTX`: that is the
variable to look for in the engine process's environment. `max_tokens` is a
ceiling: a budget the prompt leaves no room for is clamped to the room left
(one `[serve] max_tokens ... clamped` line on stderr), and only a prompt that
does not fit is refused.

## Memory and speed

The 185.5 GB on disk is not a RAM requirement. What must be resident is the
dense set: the DeltaNet and QSA projections, norms, gated-residual mixers,
embedding, shared experts and LM head. In native BF16 that is 9.2 GiB (9.9 GB),
and the engine prints it at load. Everything else is sized by a knob or by the
prompt:

| | |
|---|---|
| resident weights (native BF16) | 9.2 GiB, fixed |
| routed-expert cache | 4.7 MiB per slot per layer over 48 layers: cap 16 is 3.5 GiB, cap 32 is 7.0 GiB, cap 64 is 14.1 GiB (2.6 MiB with the [int4-g64 sidecar](#routed-experts-as-int4-g64): cap 64 is 7.9 GiB) |
| FP8 scale bank | 28 MiB, fixed; every expert's block scales stay resident so a miss is one FP8 read |
| context state | 54 KiB per token, allocated for the whole `Q38_MAXT` ceiling before `READY`: 432 MiB at the 8,192 default |
| recurrent and PLE state, prefix snapshot, cached logits | 226 MiB, fixed |
| prompt and decode workspace | at most 1.1 GiB peak, independent of context length |
| PLE n-gram table (51B parameters) | 0; sixteen 160-byte row reads per token |
| routed experts on disk | 120.8 GB, streamed |

`coli plan --model <dir> --ram <GB> --ctx 8192 --gpu none` prints this
accounting for a budget and chooses the expert cap from it.

Measured on the official checkpoint on an Intel Core i9-14900K (24 physical
cores, OpenMP 24), 61 GiB RAM, Samsung 990 EVO on ext4, GCC 15.2, Linux 7.0,
default 8,192 context, native FP8 and BF16; the engine reports RSS in binary
units. Peak RSS for an eleven-token prompt plus one generated token was
12.9 GiB at cap 16, 16.5 GiB at cap 32 and 21.5 GiB at cap 64, with TTFT
within 0.6 s across the three. Cap 32 is the short-request knee on this disk;
it fits a 24 GB machine, and cap 64 wants 32 GB. A 16 GB machine is below the
floor once the cache, context bank and workspace are added.

A full `tools/datapoint.py` campaign at `8563799` at cap 32: one persistent
`SERVE=1` engine, page cache evicted before load, greedy decoding, 128
completion tokens per request; one cold request, one warm-identical repeat of
it, then four different prompts in fixed rotation as the primary workload.
Engine load 11.2 s; cold and buffered `iobench` 2.26 and 2.55 GB/s:

| phase | prompt tok | request s | TTFT s | decode tok/s | hit | RSS |
|---|---:|---:|---:|---:|---:|---:|
| cold | 31 | 129.5 | 20.6 | 1.17 | 58.8% | 16.6 GiB |
| warm-identical (exact prefix reuse; upper bound) | 31 | 107.7 | 0.01 | 1.18 | 63.8% | 16.6 GiB |
| rotating prompts, median of four (primary) | 35 to 40 | 140.2 | 23.8 | 1.09 | 53.8% | 16.6 GiB |

Of the 140 s median request, 96 s was synchronous expert disk service, 17 s
expert matmul, 14 s attention and 2.6 s LM head. One decode token routes ten
of 512 experts in each of 48 layers, 4.7 MiB each: 2.2 GiB of expert weights
when nothing is cached and roughly half that at the cap-32 hit rate, so at this
cache size the engine spends about two thirds of every request waiting on the
disk, and the planner labels cold expert reads as the expected bottleneck.

## A long context

The model reads up to 262,144 positions (`--ctx 262144`). Twelve of its 48 layers keep K and V
(two heads of 256) and an index key of 128 per position: about 55 KB a position in float32, 14.5 GB
at the full context. What a long context costs is what it takes from the experts' caches, so:

- **K and V in float16** (`Q38_KV`, on when serving): the CUDA chain's mirrors take 2 bytes a value
  instead of 4. At 262,144 positions the chain keeps 12.86 GiB instead of 19.23, and the card's
  expert budget goes from 0.65 GB to 7.03 GB.
- **The RAM plan prices one prompt segment, not the context**: serve reads a prompt in segments
  (8,192 rows with a dense chain, 2,048 without; `COLI_PROMPT_SEGMENT`), so a forward's row buffers
  hold one segment. The plan used to price the whole context as one forward: 38 GB at 262,144
  positions, and no expert cache in RAM (`coli serve` started at 10 slots a layer).

Qwen3.8-Flash-Next IQ2_XS on an RTX PRO 4000 (24 GB) with 62 GB of RAM, served on the CUDA chain, a
452-token prompt and 128 tokens:

| context | prompt | decode | RAM cache, slots a layer | card's expert budget |
|---|---:|---:|---:|---:|
| 65,536, before | 188 tok/s | 48.4 tok/s | 512 | 12.5 GB |
| 131,072, before | 132 tok/s | 43.6 tok/s | 337 | 8.6 GB |
| 262,144, before | 15.6 tok/s | 9.6 tok/s | 10 | 0.65 GB |
| 262,144, the plan's segment | 84 tok/s | 21.9 tok/s | 490 | 0.65 GB |
| 262,144, and K/V in float16 | 149 tok/s | 45.7 tok/s | 490 | 7.03 GB |
| 65,536, 2.1.0 | 208 tok/s | 52.2 tok/s | 512 | 14.1 GB |
| 131,072, 2.1.0 | 190 tok/s | 51.9 tok/s | 512 | 11.7 GB |
| 262,144, 2.1.0 | 151 tok/s | 42.9 tok/s | 489 | 7.03 GB |

The last three rows are v2.1.0 (`main` at 0a5504a1) measured again the same way, the better
of two runs (`bench_serve.py`, a fresh 452-token prompt, then 128 streamed tokens; the
request's HTTP included).

## An agent's turns

A model with recurrent layers continues only from a state it kept: the live state (where the last
answer ended) or the prompt-end snapshot. A turn whose prompt leaves both earlier reads the whole
conversation again. Hermes Agent (a 14,785-token prompt with its tools) did so at every turn, for two
reasons, both answered in the engine:

- **The answer comes back without its reasoning.** The model wrote `<think>` and a line break; the
  next prompt renders that answer as `<think>`, two line breaks and `</think>`. The snapshot, taken
  after `<think>`, missed by one token (14,809 of 14,810). It is now taken where the answer starts,
  past `<|im_start|>assistant\n`, when only the answer's opening follows it.
- **A short request between two turns** (Hermes asks for the conversation's title after the first)
  took the only state there is. The conversation is now parked for it (`COLI_PARK`): its tokens,
  its recurrent state and the K/V rows the request may write over, put back when the request ends.

Qwen3.8-Flash-Next IQ2_XS on the CUDA chain, Hermes's second turn (14,810 tokens): 86 s before,
4.9 s after (14,783 tokens reused, 27 read). `COLI_PREFIX_LOG=1` says, for a prompt that reuses
nothing, how far it follows the live state and the snapshot and the text where it stops.

The other engines that serve one conversation park it the same way (`park.h`): qwen36 (Qwen3.6,
Flint, Muse Spark, Qwen3-Coder, LFM3), olmoe, colibri.c (GLM-5.2, Mistral-Large-4), deepseek_v4,
deepseek_v41, kimi_k3, mimo and inkling. With the same agent's requests (its tools, a title request
after the first turn), the second turn after the title: Qwen3.6-35B on the CPU 51.6 s before,
3.3 s after; OLMoE-1B-7B on the CPU 39.9 s before, 6.5 s after, every answer identical to the same
conversation without the title. OLMoE, attention alone, also resumes where a prompt leaves the
held state (an answer sent back without its reasoning, a changed turn) instead of reading it all.

### Every prompt kept: the prefix store

The live state, the prompt-end snapshot, the system prompt's pin and a parked conversation each hold
one place, and a pin only the recurrent state: its rows must still be where they were. An agent with
two system prompts (two roles, two tool sets) wrote one over the other, so each new conversation read
its system prompt again; a conversation back after another system prompt took the slot, or sent by
the gateway to the other slot, read everything. `prefix_store.h` keeps every prompt read, as qwen36
does ([qwen36.md](qwen36.md#the-prefix-store)): the attention layers' K/V and index rows (the MTP
head's with them) in blocks of 256 tokens named by their tokens, shared by every prompt that starts
with them, and checkpoints of the rest (the DeltaNet recurrences and conv windows, the PLE ring and
history, the MTP head's place) where a prompt's messages start (`<|im_start|>`) and where a turn ends.
A request takes the deepest checkpoint its prompt starts with when it reaches further than what the
slot holds, in any slot. The MTP head's rows stand below its own length, so a checkpoint is kept
only when its whole blocks hold every head row: a block other prompts share is whole.

MEASURED

`tests/test_qwen38_prefix_store.py` holds every request that took the store to a fresh engine
reading the same prompt with the store off, each step's top five logits to the last digit: a new
conversation on the same system prompt, the first conversation back after another system prompt
took the slot, two slots with the conversation on the other one, the MTP head on (the same bytes),
a budget of nothing, the store off, a read-out reading everything; `QWEN38_PS_BACKEND=vulkan` runs
both engines on the dense chain (Lavapipe in `tests/vulkan_engines.sh`). Leaving out the rows or
the state makes it fail. `COLI_PREFIX_STORE=0` or `COLI_KV_PREFIX=0` turns it off.

A parked conversation that comes back now lowers the MTP head's device mirror too: it held the short
request's rows, and the head's drafts read them (the answer the same, the drafts worse).

## Routed experts as int4-g64

Optional. Decode waits on routed experts: a miss is a disk read, and how many
experts fit in the cache decides how often that happens.
`tools/convert_qwen38_experts_int4.py` rewrites them as int4 with one f32 scale
per 64 inputs into `<model>/experts-int4g64/`, next to the FP8 shards, which it
only reads; qwen38 picks the directory up by itself. It converts Qwen4-35B-A3B's
FP8 checkpoint the same way ([its numbers](#qwen4-35b-a3b)).

```sh
python3 c/tools/convert_qwen38_experts_int4.py --model ~/Models/Qwen3.8-Flash-Next-FP8 --plan
python3 c/tools/convert_qwen38_experts_int4.py --model ~/Models/Qwen3.8-Flash-Next-FP8
```

| | FP8 (release) | int4-g64 sidecar |
|---|---|---|
| bytes per expert | 4,915,200 (scales in the 28 MiB resident bank) | 2,764,800: codes 2,457,600, scales 307,200 |
| experts per GiB of cache | 218 | 388 |
| cap per GiB of cache, 48 layers | 4.5 | 8.1 |
| all routed experts on disk | 120.8 GB | 68.0 GB, in addition to the FP8 shards |

The values are the ones the engine computes from the release (e4m3 byte times
its block's `weight_scale_inv`), quantized as `tools/convert_qwen36.py --ebits 4
--gs 64` does: per 64 inputs, scale = absmax / 7, code = round half to even of
w / scale, clamped to [-8, 7]. The codes are stored as v+8 in `expert_ffn.h`'s
planar layout and multiplied by its f32 kernel, activations staying f32 as on
the FP8 path. On synthetic Gaussian weights at the release's geometry the
relative L2 error is 10.9% per matrix; the converter prints the mean and the
worst per layer on the real weights, where it measured 11-12% per layer and
17.5% for the worst single matrix.

Measured on the release (Ryzen 7 PRO 8700GE, 16 threads, 61 GiB, NVMe; the
same binary with `Q38_EXPERT_INT4=0` and `=1`, `OMP_NUM_THREADS=8`). Perplexity,
teacher-forced over four 504-token chunks at cap 96:

| chunk | FP8 | int4-g64 |
|---|---|---|
| 0 | 4.23 | 4.20 |
| 1 | 11.64 | 11.74 |
| 2 | 10.94 | 11.04 |
| 3 | 16.04 | 16.97 |

On average +0.017 nats per token. Three chunks move by under 1%; chunk 3 moves
by 5.8%. Greedy answers stay on the same reasoning with a few words changed.

Decode, 100 tokens of one prompt, the model's files dropped from the page cache
before every run, load average under 2.5:

| cap | FP8 | int4-g64 |
|---|---|---|
| 32 | 1.91 tok/s, 14.4 GB RSS, 45.8% hits | 2.87 tok/s, 11.6 GB, 46.4% |
| 64 | 2.27 tok/s, 21.4 GB, 59.1% | 3.25 tok/s, 15.2 GB, 59.4% |
| 96 | 2.56 tok/s, 28.5 GB, 68.0% | 3.55 tok/s, 19.2 GB, 67.8% |
| 170 | | 3.99 tok/s, 28.0 GB, 79.2% |

At the same cap int4 is 1.4-1.5x faster, because each miss reads 56% of the
bytes and the routed-expert compute halves (55 to 31 ms per decode forward at
cap 96). At the same RAM, FP8 at cap 96 (28.5 GB) against int4 at cap 170
(28.0 GB), it is 1.56x faster: the RAM that held 96 experts per layer holds 170.

The converter streams: one expert per worker in flight, so peak RAM is a few
hundred MB for the writer (records queue there while the disk catches up; at
most one layer, 1.4 GB) plus 0.11 GB per worker, whatever the model size. On a 12-thread laptop
CPU (i7-1355U) and a synthetic snapshot of the release's expert geometry a
layer is 22 s of compute with 12 workers; the disk sets the rest. It is
resumable: a layer is written to a `.part` file and renamed when whole, and
`index.json` lists the layers done, so a second run continues where the first
stopped. A run against a snapshot whose `config.json` or expert shards changed
is refused.

Layout: one safetensors file per layer (`layer-NNN.safetensors`) and
`index.json`. Every expert is one record, so a miss is one read:

```
gate codes U8 [I, H/2] | up codes U8 [I, H/2] | down codes U8 [H, I/2] |
gate scales F32 [I, H/64] | up scales F32 [I, H/64] | down scales F32 [H, I/64]
```

named like the release's tensors (`...experts.E.gate_proj.weight`, and the same
name plus `.qs` for its scales). The data region of each file starts on a
4096-byte boundary; at the release's geometry a record is 675 pages, so every
record is page aligned. `index.json` carries the format name and version, the
geometry, the group size, the record size, the layers done and `complete`;
the engine refuses a sidecar whose index or files disagree with `config.json`
and skips (with a line on stderr) one still being written.

`Q38_EXPERT_INT4=0` keeps the snapshot's FP8 experts; `=1` refuses to start
without a complete sidecar. Every expert path reads the sidecar: the single LRU
load, the parallel batch reads (`Q38_EXPERT_PARALLEL_READS`), the prefetch, the
prefill batch and `COLI_MAP_EXPERTS=1`. The startup line names the expert
representation, the bytes of one expert, what the cache costs full at the
given cap, and how many experts per layer the RAM available at that moment
would hold. `coli plan` and `--auto-tier` size the cache cap with the
sidecar's records, and the card with them for a whole int4-g64 sidecar (no VRAM
for a low-bit one, where `--gpu` and `--vram` are refused). The CUDA expert tier takes a whole
int4-g64 sidecar ([below](#the-int4-g64-sidecar-on-the-cuda-tier)); with a low-bit
sidecar or a partial int4 one it stays off, trunk included. A build with
Vulkan too (`VK=1 CUDA=1`, what `coli setup` builds on an NVIDIA card) hands the
sidecar's experts (int4-g64 and the low-bit ones) to the Vulkan tier and its dense
chain, on the same card, when `COLI_CUDA=1` and `COLI_VULKAN` is unset: its host pool
serves the experts the card leaves, which the CUDA tier computes on the CPU.
`COLI_VULKAN=0` gives a whole int4-g64 sidecar to the CUDA tier and keeps the
low-bit ones on the CPU. On an RTX PRO 4000 (24 GB) with 62 GB of
RAM, the release with the int4-g64 sidecar (64 GiB of experts), a 215-token prompt
and 128 tokens, runs 2 to 4: 100-102 / 23.7-24.9 tok/s (prefill / decode) with the
handoff, as with `COLI_VULKAN=1`; 9-18 / 6.3-6.8 with the experts on the CPU; and
7.2-7.4 / 3.1-3.2 with the snapshot's FP8 experts on the CUDA tier
(`Q38_EXPERT_INT4=0`), where 3098 of them fit the card and the rest of the
176 GB comes from the disk. The Segment and Edge adapters keep the snapshot's
experts.

`make -C c qwen38-tiny-int4-check` converts the FP8 tiny fixture (experts
scaled by 3, so that they move the logits beyond the oracle's tolerance) and
gates on the int4 matmul against a dequantized f32 reference, the converter's
round trip against the FP8 source, the engine reproducing the float32
reference of the dequantized sidecar through every expert path with the last
logits identical to the bit across them, and the CUDA tier taking the int4
experts on the fake backend (its int4 mode, planar sources, each expert copied
inside the call) with the reference still reproduced.

### The sidecar on several drives

A sidecar can be read from copies on other drives. `COLI_MODEL_MIRROR` lists
directories that each hold a copy of the sidecar directory (`<dir>/experts-int4g64/`
or the low-bit one in use; the FP8 shards need not be there). A file of a copy is used
only when its size and safetensors header equal the primary's, so a partial or stale
copy leaves those files on the primary. Each record is read from the drive a hash of
its (layer, expert) picks, in shares set by `COLI_DISK_WEIGHTS=<primary>,<mirror>[,...]`
(relative read bandwidth; equal shares when unset, no probe; a list that is not one
positive weight per drive is refused). The same expert always comes from the same
drive and every copy holds the same bytes, so tokens and logits do not move. The
startup prints the split and the run's end the reads each drive served:

```
[qwen38 MIRROR] 2 replicas of experts-int4g64/, split COLI_DISK_WEIGHTS: primary 64/256 mirror 192/256
[qwen38 MIRROR] reads: primary 18 (0.000 GB) | mirror1 44 (0.000 GB)
```

The snapshot's own FP8 experts, and `COLI_MAP_EXPERTS=1`'s mappings, stay on the
primary. `make -C c qwen38-tiny-mirror-check` runs the int4 fixture with one and two
copies (tokens and last logits equal to the run without them, every drive serving
reads), a differing file, and bad weights.

## Routed experts as MXFP4 (AMD Quark)

AMD publishes the model with its routed experts quantized to MXFP4 with Quark
(OCP microscaling: e2m1 values two to a byte, one E8M0 exponent per 32
inputs, 4.25 bits a weight). `tools/convert_qwen38_experts_mxfp4.py` copies
those bytes, unchanged, into `<model>/experts-mxfp4/` next to the FP8 release,
which it only reads; nothing is quantized again.

```sh
python3 c/tools/convert_qwen38_experts_mxfp4.py --model ~/Models/Qwen3.8-Flash-Next-FP8 \
    --quark ~/Models/Qwen3.8-Flash-Next-MXFP4 --plan
python3 c/tools/convert_qwen38_experts_mxfp4.py --model ~/Models/Qwen3.8-Flash-Next-FP8 \
    --quark ~/Models/Qwen3.8-Flash-Next-MXFP4
```

| | FP8 (release) | int4-g64 sidecar | MXFP4 sidecar |
|---|---|---|---|
| bytes per expert | 4,915,200 | 2,764,800 | 2,611,200 (2,613,248 with its pad) |

The layout is the int4 sidecar's (one `layer-NNN.safetensors` per layer and
`index.json`, resumable, refused when its index or files disagree with
`config.json`), with one record per expert starting on a 4096-byte boundary:

```
gate scales U8 [I, H/32] | down scales U8 [H, I/32] | up scales U8 [I, H/32] |
gate e2m1 U8 [I, H/2] | down e2m1 U8 [H, I/2] | up e2m1 U8 [I, H/2] | pad
```

named like Quark's tensors (`...experts.E.gate_proj.weight_scale` and
`.weight`, under the release's prefix) and read as `quant.h`'s
`matmul_mxfp4` reads them: w = e2m1(nibble) x 2^(scale - 127), the low nibble
the even column. Before a layer is written the converter checks every
expert's dtypes and shapes, refuses the E8M0 NaN (255), and compares four
experts of the layer, dequantized, with the FP8 release's (cosine per matrix,
`--min-cos`, 0.95 by default): a nibble order, a scale axis or a name mix-up
shows as a cosine near 0.

`make -C c qwen38-tiny-mxfp4-generate` builds the tiny fixture with MXFP4
experts (`tools/make_qwen38_tiny.py --mxfp4-experts`): the experts rounded to
MXFP4, written under `quark/` with Quark's names and as FP8 shards that hold
the same values exactly, converted, and checked record by record against the
Quark bytes and value by value against the FP8 shards. Its `ref.json` is the
float32 reference of those values.

`Q38_EXPERT_LOWBIT=mxfp4` runs the routed experts from the sidecar: one read
per miss of 2.6 MB instead of 4.9 MB, multiplied by `quant.h`'s
`matmul_mxfp4`, the kernel the other MXFP4 engines use; a row's result does
not depend on how many rows the call carries, so decode and the prompt batch
give the same bits. The sidecar is used only when asked for (the int4-g64 one
is the only sidecar picked up unasked), refused when its `index.json` or a
record disagrees with `config.json`, and an incomplete one is refused rather
than falling back to FP8. The trunk, the shared expert and the MTP head stay
the FP8 snapshot's. The CUDA and the Vulkan expert tiers do not take MXFP4
experts yet: with `COLI_CUDA=1` or `COLI_VULKAN=1` they stay on the CPU, with a
line saying so.

`make -C c qwen38-tiny-mxfp4-check` runs the engine on the fixture's sidecar
through the single, batched, prompt-batch and mapped expert paths at caps 1, 2
and 4: every run reproduces `ref.json` with the last logits identical to the
bit across paths, the same fixture's FP8 experts give the same tokens and
last logits within cosine 0.99999, and every refusal above is checked in its
own process.

## Speculative decoding with the MTP head

On by default from 1.13.0 when the checkpoint has it (`Q38_MTP=0` turns it off, and
`Q38_MTP=1` refuses a checkpoint without it). The release carries one more decoder layer under
`mtp.*` that reads the model's four hyper-connection streams at a position
together with the next token's embedding and predicts the token after it.
The engine loads it and decodes speculatively: after each token the head
drafts the next one, and one forward over both (S=2) returns the logits of the
first as a plain decode step would while it checks the draft. When the token
picked from those logits equals the draft, the second row's logits answer the
next step with no forward; when it does not, the second row is undone: the
Gated DeltaNet and PLE state go back to a copy taken after the first row (a
pointer swap, nothing is recomputed) and the attention, indexer and prefix
records go back one position.

Every row of the verify forward is computed as a decode step computes it, so
the output is the output of plain decoding, token for token and logit for logit,
greedy or sampled (a sampled token that happens to equal the draft is an
accepted draft). The CUDA expert tier is the exception it already is: its float
order follows which experts are resident when.

The head is built only from blocks the engine already runs for its own layers:
the decoder layer is a QSA attention layer with its indexer, gated residuals,
the MoE with its shared expert, the head's own hyper-connection mixer and the
shared `lm_head`. The tensors do not say how `pre_fc_norm_hidden` (4 x 2560
wide) groups the model's four streams before `fc_hidden` maps each of them, so
`Q38_MTP_WIRING` selects it (`c/qwen38_core.h`, "the MTP head"): `b`, the
default, normalizes each stream on its own, the way the hyper-connection norms
do; `a` normalizes the four streams as one vector and stays as a diagnostic.
The output does not depend on the choice. The acceptance rate does, and on the
release it picks `b`.

Every run prints its line, and a served request prints one per turn, on stderr:

```
[qwen38 MTP] run: 1.94 tokens/forward (51 forwards per 99 tokens) | acceptance 94.1% (48/51 drafts) | wiring b
```

Tokens are the decode tokens after the prompt and forwards the forwards that
produced them. The head's routed experts stay the snapshot's FP8 with or
without the int4-g64 sidecar (one layer read for at most two rows per draft is
a small share of the expert traffic); their cache holds `Q38_MTP_CAP` experts,
by default the cap every layer has, or every expert of the head on an integrated GPU with
32 or more compute units, the expert tier and the dense chain on
([vulkan.md](vulkan.md#the-chain-on-a-radeon-780m)). The startup line prints what it costs.

Beside the CUDA chain the head's layer runs on the card (`Q38_MTP_CHAIN`) and its routed
experts too, quantized at the start from the head's Q8_0 file to Q2_0 (0.66 GiB for 512,
`COLI_CUDA_CHAIN_MTP_CARD`): a draft costs 0.6 ms of the card, and its list of tokens is scored
on the card from the lm_head's rows there. Where they reach the card the head drafts by default,
three drafts a verify cut by their probabilities over a list of 64,000 tokens (32,000 for Qwen4's
248,320-token vocabulary, where the list's rows cost more of a faster step); where they do not
it stays off unless `Q38_MTP=1` asks for it. With fewer than half of the main experts on the
card the head drafts once a verify instead (it used to stay off): the second row costs a
quarter of a step and seven drafts in ten stand, the deeper ones one in seven (Qwen4-35B-A3B
IQ3_XXS on 7.4 GiB of free VRAM, 131072 positions: 52-61 tok/s without the drafts, 64-67 with one). Qwen3.8-Flash-Next IQ2_XS on an RTX PRO 4000, served,
512-token answers: 53.3-54.0 tok/s without the head, 71.7-72.3 with it.

### Measured

On the release with the int4-g64 sidecar (Ryzen 7 PRO 8700GE, 16 threads,
61 GiB, NVMe; model files dropped from the page cache before every run, load
average under 2, `OMP_NUM_THREADS=8`, 100 new tokens). Greedy output was
byte-identical to MTP off in every run.

| prompt, cap | wiring | acceptance | tokens/forward | tok/s |
|---|---|---|---|---|
| raw text prompt, cap 96 | MTP off | | | 3.57 |
| | a | 92.2% (47/51) | 1.90 | 3.97 |
| | **b** | **96.0% (48/50)** | **1.94** | **4.01 (+12%)** |
| | c | 78.2% (43/55) | 1.77 | 3.76 |
| chat-template coding prompt, cap 170 | MTP off | | | 4.15 |
| | a | 84.9% (45/53) | 1.83 | 4.58 |
| | **b** | **94.1% (48/51)** | **1.94** | **4.74 (+14%)** |
| | c | 63.3% (38/60) | 1.62 | 4.21 |

`c` was a third reading (the normalized streams averaged into one vector
before a single `fc_hidden`). It came last on both prompts and was removed.
The means of the head's norm weights are -0.76 (embedding), -0.33 (hidden) and
3.79 (mixer), consistent with norms that scale by 1 + w like every other norm
of the model.

Nearly two tokens per forward gives only 12-14% more tokens per second here
because the forward is not where the time goes. A verify forward feeds two
tokens, and each token routes its own 10 experts per layer. Consecutive tokens
share on average 3.2 of their 10 experts per layer (measured on a
`ROUTE_TRACE` of 199 tokens), so a pair needs almost twice the experts of a
single token. At cap 170 the cache missed 74 experts per token whether the
tokens went one at a time or in accepted pairs. The disk reads for experts are
therefore the same with MTP and without it. What MTP saves is the dense part
of the forward, read once per forward instead of once per token: the trunk
matrices, DeltaNet, attention and `lm_head`. Where the routed experts fit in
RAM, those disk reads go away and the dense part is a larger share of each
token, so the gain should be larger. That case has not been measured.

### Deeper verifies and prompt lookup

`Q38_MTP_DRAFTS` lets the head draft up to 3 tokens per verify: each draft past the
first reads the head's own streams from the row before, with the draft just proposed.
The verify copies the DeltaNet and PLE state after each of its rows but the last, so a
rejection after row `k` restores the state after row `k`. `Q38_MTP_DRAFTS=0` lets a gate
pick the depth per verify from the measured acceptance by position and the measured
cost of a verify by its rows. Prompt lookup (on by default) adds drafts (up to 5, from
the context's n-grams), and a verify carries whichever proposal is worth more. The
output stays that of plain decoding. Measured on the release with the int4-g64 sidecar: 4.94 tok/s at two drafts against 4.71 at one and 4.12 without MTP on the CPU (2.75 tokens per forward), 4.55 against 4.39 and 3.91 with the Vulkan tier and chain on a Radeon 780M, so two drafts is the default (one on an integrated GPU with 32 or more compute units, the tier and the chain on). The details, the settings and the
tests are in [speculative.md](speculative.md).

`COLI_DFLASH=<dir>` drafts with a DFlash2 drafter (`incoai/Qwen3.8-Flash-Next-DFlash2`) in
the head's place on the CUDA chain, its context the four streams after its target layers
(their sum). On Qwen3.8-Flash-Next IQ2_XS it is at the head's pace at best (3 drafts: 92.0 /
70.5 / 71.8 tok/s code, prose, a list, the head 91 to 97 / 70 to 71 / 80 to 90): each verify
row brings its own experts, so the head's cheaper drafts stay the default; see
[speculative.md](speculative.md#dflash2).

`make -C c qwen38-tiny-mtp-check` adds a head with random weights under the
release's names to the three tiny fixtures and gates on the head's draft
logits against a float32 reference of both wirings
(`c/tools/qwen38_mtp_ref.py`), and on byte-identical output with drafts and
without them across caps, prefill batching, both trunk formats, BF16, FP8 and
int4 experts, text and serve, with drafts all rejected, all accepted and
alternating.

## GPU: Vulkan expert tier

In a `VK=1` build, `COLI_VULKAN=1` puts the trunk on the Vulkan device (as before)
and the routed experts of the model's layers on the shared Vulkan expert tier
(`c/vk_tier.c`, [vulkan.md](vulkan.md#the-routed-expert-tier-vk_tierc)): a cache of
experts in device memory, filled at startup from `.coli_usage` (`coli setup` ships a
starting one) and adapted while
you chat, whose experts the device computes while the CPU computes the rest of the
step. It takes every expert form this engine reads: the int4-g64 sidecar's planar
records (as int4 groups of 64 on the device), the release's FP8 with the 128x128
block-scale bank (fmt 12, the block scale repeated over its rows), BF16. Decode and
prefill both use it; an MTP verify's two rows take the device's per-row route, so
they get a decode step's bits; the MTP head's own layer goes on the tier as an extra
layer on a discrete GPU (`COLI_VK_TIER_MTP`, [vulkan.md](vulkan.md#the-mtp-heads-layer-on-the-tier-coli_vk_tier_mtp)). Every
expert's output joins its row in rank order, device or not.

```bash
make -C c qwen38 VK=1
COLI_VULKAN=1 SNAP=<checkpoint> ./c/qwen38 96 8 prompt.txt    # experts; the trunk too on a discrete GPU
COLI_VULKAN=1 COLI_VK_DENSE=0 ...                              # experts only, trunk on the CPU
COLI_VULKAN=1 COLI_VK_DENSE=1 ...                              # trunk on the device on any GPU
```

On a GPU that shares the CPU's RAM (an integrated GPU, Lavapipe) the trunk stays on
the CPU by default while the tier is on; the startup line says where it went and why.

On an integrated Radeon 780M the tier with the trunk on the CPU decoded at
3.80 tok/s against the CPU's 3.51 and reached the first token of a 512-token prompt
in 38.3 s against 43.9 s; the trunk on the device cost more there than the tier
gained. The budget, the knobs (`COLI_VK_TIER*`), those measurements and what they
leave out are in [vulkan.md](vulkan.md#the-routed-expert-tier-vk_tierc). With
`COLI_CUDA=1` as well, the CUDA tier below wins.

## GPU: CUDA VRAM expert tier

With `CUDA=1` the engine links the same expert tier as Qwen3.6
(`c/qwen36_tier.c`, [qwen36-cuda-tier.md](qwen36-cuda-tier.md)) in its
**fp8 streaming mode**. Nothing about the model or the RAM cache changes:
experts still stream from disk into the per-layer LRU (`cap`), and the tier
keeps its own copies of the hot ones in VRAM as a third stage above it,
disk -> RAM LRU -> VRAM. Routed experts that are resident are computed on
the GPU (`grouped_hidden_f8w_dual` / `grouped_down_f8w` from #817: e4m3
bytes plus the checkpoint's `[ceil(O/128), ceil(I/128)]` block scales, no
conversion); the rest run on the CPU as before. Every expert the CPU
computes is reported to the tier, which copies the 4.7 MiB slab and the
three scale tables during that call -- the RAM slot may be recycled by the
next token -- and promotes it when it has room or when it is hotter than
the coldest resident expert on its device (budget-neutral swap). Prefill,
the DeltaNet recurrence, QSA and the PLE table stay on the CPU; the dense
trunk goes to the GPU as well, see below.

```bash
make -C c qwen38 CUDA=1 CUDA_ARCH=native      # NVCC=/usr/bin/nvcc on distro CUDA
COLI_CUDA=1 COLI_GPUS=0,1 CUDA_EXPERT_GB=auto COLI_TIMERS=1 \
OMP_NUM_THREADS=<physical cores - 1> OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=close \
SNAP=<checkpoint> N_NEW=200 ./c/qwen38 128 8 prompt.txt
```

`coli chat --gpu <n>` does the same through the planner (`supports_accelerator`
in the `qwen38` descriptor). The tier reports next to the cache hit rate:
resident experts, uploads, VRAM hits and misses, LFRU swaps. Requirements:
native FP8 routed experts (`Q38_NATIVE_FP8=1`, the default) with every layer's
block-scale bank resident; a checkpoint that falls back to the per-matrix
scale loader stays on the CPU and says so.

**The card's allowance.** `CUDA_EXPERT_GB` is what each card gives the tier,
the dense trunk and, with the CUDA chain, the chain's own buffers, in GB. Unset,
`0` or `auto`, it is the card's free memory less 1 GB; the start prints both,
`[qtier] dev 0: <free> GB free, allowance <GB> GB`. `coli chat --vram <GB>`
passes its number as `CUDA_EXPERT_GB`; `--gpu` alone leaves it to the engine.
`COLI_VK_TIER_GB` is the Vulkan tier's and does not size this one.

**What a VRAM budget buys.** The routing of Qwen3.8-Flash-Next has no hot set
that carries over between prompts: the 1,400 experts (5.8 % of the model) that
were hottest in one 100-token run covered a different prompt's routes at
chance level (4.7 %; two cards, 2,800 experts: 9.3 % against 11.5 % chance;
rank correlation of expert frequency per layer between the two runs -0.2). A
heat file from an earlier run therefore does not help, and the engine does no
warmstart of the fp8 tier. (A GGUF is another case: the tier holds its experts
as the file has them and fills the card at the start, the history's most used
first, `.coli_usage`; `COLI_CUDA_TIER_WARM=0` turns that off. See
[gguf.md](gguf.md#what-the-engines-do-with-the-blocks).) Inside a run the
locality is strong -- on the route trace of a 315-token prompt plus 100
generated tokens, an LRU of 32 slots per layer serves 55 % of decode routes,
64 serve 79 %, 128 serve 90 % -- so the tier earns its VRAM by promotion at
touch time: with the RAM LRU at cap 128, one 8 GB card served 45 % of decode
routes from VRAM on the real checkpoint, two cards 59 %.

**VRAM per expert.** The tier charges what `cudaMalloc` takes, not the payload:
an allocation above 1 MiB rounds up to a multiple of 2 MiB, so each 1.56 MiB
expert matrix occupies 2 MiB and an expert costs 6.03 MiB of VRAM for 4.69 MiB
of bytes. A 6.5 GB budget holds about 1,080 experts. (Qwen3.6's int4 matrices
are exactly 512 KiB and are served exactly, so its accounting was already
right.) Pooling experts into one arena per device would recover the 22 %; it
is not done yet.

**What it is worth on this machine -- measured, not projected.** Threadripper
PRO 3945WX (12 cores, `OMP_PLACES=cores`), 94 GB, checkpoint in the page cache,
prompt of 315 tokens plus 100 generated, cap 128, `COLI_TIMERS=1` decode bank
(the `Speed` line the engine prints divides by the whole generation time
including the prompt; the numbers below are decode only):

| | CPU only | tier, one 8 GB card | tier, two cards |
|---|---:|---:|---:|
| VRAM share of routed experts | -- | 45 % | 59 % |
| routed-expert GEMV on the CPU, ms/token | 192 | 126 | 93 |
| decode, ms/token | 806 | 808 | 808 |
| decode tok/s (three runs each) | 1.14 - 1.24 | 1.20 - 1.24 | 1.21 - 1.24 |
| greedy tokens | identical | identical | identical |

A decode token costs about 0.8 s here: 260 ms dense kernels (BF16 trunk and
the DeltaNet projections), 244 ms expert reads (page-cache copies of the cap
misses), 192 ms routed-expert GEMVs on the CPU (0.5 ms for the three FP8
matrices of one expert), 42 ms LM head, 24 ms QSA, 19 ms shared expert. The
tier removes 66 - 99 ms of GEMV time and spends about as much on its own
per-layer issue/take round trips and on staging the experts it promotes, so
the wall time does not move. The parity holds, the plumbing is exercised on a
real checkpoint, and the honest summary is: on a machine of this class the
expert tier is not where Qwen3.8's decode time is. The dense trunk (a third of
the token) and the expert reads (another third, a RAM-cap question) are.

### The int4-g64 sidecar on the CUDA tier

With a whole int4-g64 sidecar ([above](#routed-experts-as-int4-g64)) and `COLI_CUDA=1`, in a
build without Vulkan or with `COLI_VULKAN=0`, the tier runs in its int4 mode, Qwen3.6's: a
scale per 64 inputs, fed the planar blocks a RAM slot holds (`qt_source_planar`). It copies
each expert inside `qt_note` (`qt_note_copies`), as it does FP8 ones: the RAM cache recycles
its slots, and a slot the CPU keeps interleaved by 16 comes back through a buffer of the
thread's. The warm start reads the sidecar's records, the history's most used first
(`.coli_usage`; `COLI_CUDA_TIER_WARM=0` turns it off), and the CUDA chain is on by default with
a decode step's routed experts in the frame. On Qwen4-35B-A3B the card holds 9,619 of the
10,240 experts after the trunk and the chain, and decodes at 69.8-76.7 tok/s
([numbers](#qwen4-35b-a3b)).

The experts the card does not hold go to the chain's host pool (`COLI_CUDA_CHAIN_POOL`), as a
GGUF's do: page-locked RAM holding the sidecar's records as they are, the history's most used
first. A decode step's pooled slots are the CPU's, on the pool's server: its threads split each
expert's rows eight at a time while the card computes its own (`xf_dot_f32_rows` on the planar
blocks). Through the RAM cache's path one thread read each expert, about 190 us a slot of 1.69
MiB on an i5-13500, 53 ms of a decode step at `--vram 8`. A prompt chunk's GEMMs read a pooled
expert's planar blocks over the bus (`CcMoe.planar`, the f16 GEMMs; a card without them keeps the
pool off), and the chain moves no expert between the pool and the card: the card keeps the warm
start's set. A build with both backends keeps handing the sidecar to Vulkan by default, as for
the Qwen3.8 release, whose 64 GiB of int4 experts are mostly off the card. The low-bit sidecars
and a partial int4 one keep the CUDA tier off.

### The dense trunk in VRAM (stage 1)

The trunk is the largest fixed cost of a decode token and it is
bandwidth-bound: 8 GiB of BF16 matmul weights read on every token at the
memory bus's pace. With the tier on, the engine offers every dense matmul
matrix of at least 1 MiB to the tier's placer by name and layer (the
DeltaNet projections `dnqkv`/`dnz`/`dnout`, attention `attnq`/`attnk`/
`attnv`/`attno`/`qsaidx`, the hyper-connection mixers `hcad`/`hcau`/`hcmd`/
`hcmu`, the shared expert `shg`/`shu`/`shd`, the `router`, and `lmhead`);
whatever the placer accepts is quantized to **int8 per row** (scale = max|w|
/ 127, the qwen36 dnproj/lmhead format) when the tier starts -- about 2 s
for the 553 matrices, 3.96 GiB on one card -- and answers decode GEMVs from
there, one round trip per matmul (`x` up, `y` down; activations stay on the
CPU). Prefill rows (S > 1) and any backend failure take the CPU path, which
holds the same int8 rows (see [the trunk on the CPU](#the-trunk-on-the-cpu-int8-rows)). The placer takes the trunk before the experts (it is
read on every token), so on an 8 GB card about 2 GB remain for hot experts;
`coli plan` prices it the same way (`4.0 GB int8 trunk + ... hot tier`).

| variable | effect |
|---|---|
| `Q38_TRUNK_GPU=0` | keep the trunk on the CPU (experts-only tier, the behaviour before this) |
| `Q38_TRUNK_MIN_KB=<n>` | offer matrices of at least n KiB (default 1024; a round trip costs more than a tiny GEMV saves) |
| `Q38_TRUNK_SKIP=name,name` | leave the named components on the CPU (bisecting, or a component that does not pay) |
| `QT_UPLOAD_SYNC=1` | the tier's `qt_issue` waits for every in-flight upload first (tests and diagnostics: deterministic residency, no upload/compute overlap) |
| `Q38_TRUNK_CPU_INT8=0` | keep the trunk BF16 on the CPU with the f32 kernel (the numeric reference); the default is int8 rows with integer dot products, GPU or not |
| `Q38_TRUNK_SELFTEST=1` | at start, every placed matrix is checked once: GPU GEMV against the same int8 rows on the CPU (relative error printed per matrix) |

**Numerics.** GPU int8 against CPU int8 on the same rows: relative error
~1e-7 on all 553 matrices (float summation order), greedy tokens identical
over 30 tokens on the 315-token prompt and 20 on a short one. int8 against
BF16: the per-row quantization error is 1 - 3 % per matrix (largest on the
router and the hyper-connection down-mixers), and on the same prompts the
greedy text is identical to the BF16 run for the 30 tokens compared.
Perplexity on wikitext-2 (8 chunks of 512, 2048 scored tokens, llama-perplexity
protocol): 1.880 with the trunk and the expert tier on the GPU against 1.845 for
the BF16 CPU run, +1.9 %. The expert tier on its own is neutral (+0.0008 nats on
a 256-token probe), the lm_head contributes nothing, and keeping the 48 routers
in BF16 on the CPU (`Q38_TRUNK_SKIP=router`) only recovers 0.3 points (1.875):
the per-row int8 error is spread over the trunk, not concentrated in one class.
Group scales (gs 64/128) for the trunk are the lever left; that needs a kernel
format, not a placement change.

**Measured** (same machine and prompt as above, cap 224 so the RAM LRU
serves 84 % of expert reads, `COLI_TIMERS=1` decode bank, 100 tokens):

| | CPU only (BF16 trunk) | experts only, one card | trunk on one card, no experts | trunk + experts, one card | trunk + experts, two cards |
|---|---:|---:|---:|---:|---:|
| VRAM: trunk / experts | -- | 0 / 6.1 GB | 4.0 / 0.1 GB | 4.0 / 2.1 GB | 1.8 + 2.2 / 4.3 + 4.3 GB |
| VRAM share of routed experts | -- | 43 % | 2 % | 22 % | 52 % |
| resident-mm (dense trunk incl. DeltaNet proj.), ms/token | 284 | 285 | 52 | 63 | 89 |
| shared expert / lm-head, ms/token | 21 / 46 | 21 / 46 | 6 / 5 | 7 / 5 | 12 / 14 |
| routed-expert GEMV on the CPU, ms/token | 179 | 118 | 182 | 151 | 93 |
| expert-read (page-cache copies), ms/token | 168 | 164 | 162 | 160 | 145 |
| **decode, ms/token** | **744** | **754** | **557** | **523** | **466** |
| **decode tok/s** | **1.34** | **1.33** | **1.80** | **1.91** | **2.14** |
| greedy tokens (100) | reference | identical | identical | identical | identical |

Peak RSS 60.1 - 60.5 GB in every run (cap 224); TTFT 183 - 185 s in every run (the prompt's
forward stays on the CPU). On two cards the placer spreads the trunk by free room (1.8 GB on
the 3070, 2.2 GB with the lm_head on the Quadro) and the experts on both; the Quadro is the
slower card (lm-head 14 ms there against 5 ms on the 3070), which is the +26 ms of
resident-mm against one card -- and the 52 % expert share still wins by 57 ms. The trunk is
worth +34 % on its own (1.34 -> 1.80), the expert tier nothing on its own (1.33) and +6 %
on top of the trunk (1.91), because the GEMVs it saves were the small part all along; the
two-card run gets its +60 % from both. The first calibration (06.09.) gave 1.45 -> 1.76 on
the same prompt with the old binary; today's CPU baseline is 8 % lower, run-to-run scatter
of the page-cache expert reads (168 vs 149 ms), so the ratios are the comparable figures.

One thing found on the way: the backend's resident dense matvec shared its
`x`/`y` staging buffers with the asynchronous expert group. The shared
expert's three GEMVs run between `qt_issue` and `qt_take`, so with the trunk
in VRAM they overwrote the in-flight group's input and output -- no CUDA
error, only wrong tokens, worse the more experts were resident. The dense
path has its own buffers now ([qwen36-cuda-tier.md](qwen36-cuda-tier.md));
qwen36 never called the dense path inside that window.

### The DeltaNet layer on the card (`Q38_DN_GPU=1`)

With the trunk in VRAM a DeltaNet layer still crosses the bus four times per
decode token: the `dnqkv` and `dnz` results come down, the convolution, the
recurrence and the gated norm run on the CPU, and the normed rows go back up
for `dnout`. On qwen36 those round trips were 8 of 39 ms per token
([qwen36-cuda-tier.md](qwen36-cuda-tier.md#the-deltanet-layer-on-the-card-q36_dn_gpu1));
Qwen3.8 has 36 such layers of 48 value heads. `Q38_DN_GPU=1` keeps the layer on
the card: for every DeltaNet layer whose `dnqkv`, `dnz` and `dnout` the placer
put on one device, the conv ring, the recurrent state (48 x 128 x 128 f32, 3 MB
per layer) and the conv/norm weights go there too, and a decode token runs the
layer end to end in one device chain -- x up, the two in_proj GEMVs, causal
conv + SiLU, per value head the L2 norms, the decay, the delta rule, the gated
RMSNorm with `sigmoid(z)` (Qwen3.8's gate; Qwen3.6 uses `silu(z)`), the
out_proj GEMV, out down. The two gates (`a`, `b`) stay on the CPU and travel as
kernel parameters.

The host arrays remain the state's owner: a prompt (`S > 1`), an MTP verify
(`snap_after`: the CPU path takes the snapshot after its first row), a
`--pin` snapshot and the prompt cache pull the state down first; a reset, a pin
restore and a rejected draft's rollback invalidate the card's copy. A failing
GPU step turns the layer off and the CPU continues from what the card holds.
Opt-in; `tests/test_qwen38_dn_gpu.c` (`make qwen38-dn-gpu-check`) runs the tiny
fixture's oracle with the layers on the fake card.

### The chain on the card (`COLI_CUDA_CHAIN`)

On by default for a GGUF and for native FP8 experts once the CUDA tier took them;
`COLI_CUDA_CHAIN=0` turns it off (the measurement below is the FP8 checkpoint).
With the chain on, the MTP head's routed experts reach the card from a GGUF only
(`q38cc_head_card`), and where they did not the engine turns speculative decoding
with the head off (its drafts cost more than they save there; one line says so).
So on an FP8 checkpoint the default chain leaves MTP off: `Q38_MTP=1` drafts
anyway, `COLI_CUDA_CHAIN=0` keeps the head drafting on the CPU path as before.

The CUDA twin of the Vulkan chain (`qwen38_chain.h`), on the same ops table qwen36's
chain uses (`cuda_chain.h`, docs/qwen36-cuda-tier.md "The dense chain on the card"), in
`qwen38_cuda_chain.h`. Per layer, one frame on the card: the previous block's MoE output
joining the four hyper-connection streams (routed + sigmoid(gate) x shared, then
hyper += inject x block), the gated residual's read (per-stream norm, the low-rank
down/up pair, the stream mix, the inject weights), the gated attention with QSA (the
index keys into the device cache, each completed block's pooled key computed once on
the device, the indexer's top-k selection per query row, the attention over the listed
positions with the output gate) or the Gated DeltaNet (the convolution with its ring,
the recurrence with its state, the sigmoid-gated norm), the write-back, the second gated
residual, the router logits; waited for. The host routes and runs the routed experts
through the fp8 tier (`q38_moe_ex` routed only) and hands the sum up; the shared expert
runs on the card meanwhile (frame A2). At the PLE layer the n-gram rows come from the
host (disk reads, the history replayed as `q38_ple` does), the key and value projections,
the gate and the dilated convolution with its ring run on the device. The last frame
runs the final mixer and lm_head; the streams come back when the MTP head needs them.

The matrices: the tier's int8 copies where the placer put them (`Q38_TRUNK_GPU`,
`COLI_PLACE`); every other matrix of a layer, the final mixer and lm_head the chain
uploads itself, the trunk's int8 rows when the CPU holds them (the same bits), else the
BF16/F32 rows as f32. So the chain runs whatever the placement did; what it adds in VRAM
are the small matrices the placer never sees (the gated residuals' low-rank pairs, the
DeltaNet b/a rows, the PLE projections) and the state (the DeltaNet state and conv
rings, the PLE ring, the K/V, index-key and pooled-key mirrors).

State ownership as in qwen36's chain: the host's K/V and index caches canonical behind
a watermark, the pooled block keys behind one of their own; the DeltaNet state, conv
rings and PLE ring on the device while the chain runs, brought back before the host
reads them (a pinned snapshot, the prefix cache) and pushed up after the host writes
them (a reset as zeros, a restored snapshot as an upload). An MTP or prompt-lookup verify
runs row-wise (the warp GEMV computes each row on its own: a decode step's bits) and
copies the DeltaNet state, the conv rings and the PLE ring after each of its rows into a
device slot; a rejected draft swaps slot r in (`q38cc_rollback`) as the CPU swaps its
own. A lost device zeroes the state, rebuilds it on the CPU from the prefix record (the
PLE history replayed) and runs there from then on. `Q38_DN_GPU`'s per-layer step is not
set up beside the chain.

**Several conversations** (`KV_SLOTS` > 1): each conversation's state (its K/V, index and
pooled-key mirrors, the DeltaNet state and rings) has a place of its own on the card, and one
decode step takes the rows of every conversation that has one. The MTP head stays unloaded (it
drafts for one conversation). With
`COLI_KV_PLAN` the places past the first come out of what the trunk and every expert leave, so a
model whose experts do not all fit the card plans one place and the other conversations wait for
it. `COLI_KV_PLACES=N` takes N places out of the expert tier's budget instead, and the experts
the card then leaves go to the host pool. Qwen4-35B-A3B's int4-g64 experts on the RTX PRO 4000
at `--ctx 32768` with `KV_SLOTS=4`, each chat a 1k-token prompt and a 256-token answer; with
`COLI_KV_PLACES=4` a place takes 0.88 GiB, and 8,076 experts stay on the card and 2,164 go to
the pool:

| | places | 1 chat | 2 at once | 4 at once | 4 at once, first tokens |
|---|---|---|---|---|---|
| unset | 1 | 83.1 tok/s | 75.2 tok/s together | 76.4 together | 0.1, 3.6, 6.7, 10.3 s |
| `COLI_KV_PLACES=4` | 4 | 81.7 | 99.8 together | 129.1 together (32.8-43.6 each) | 0.0, 0.1, 1.1, 2.1 s |

**Measured** (RTX 3070 alone, the FP8 checkpoint, the trunk's 553 matrices as int8 in VRAM, the
tier at 16 % hits behind it, the usual 49-token prompt, 100 new tokens, two runs each):

| | TTFT | tok/s, the run | ms per token | resident-mm per forward | DeltaNet | QSA | PLE | lm_head | shared |
|---|---|---|---|---|---|---|---|---|---|
| `Q38_DN_GPU=1` (the per-layer step, #1870) | 19.0-19.1 s | 1.22 / 1.26 | 612-632 | 172 ms | 161 | 23 | 12 | 26 | 23 |
| `COLI_CUDA_CHAIN=1` | 17.7-17.9 s | 1.41 / 1.43 | 526-535 | 74 ms (the chain waits 68) | in the chain | in the chain | in the chain | 10 | 0.4 |

The chain takes the whole dense part at once (-15 % per token, 1.2 s off the first token);
the token stays the experts': about 1 s of expert reads per forward (24,576 FP8 experts
behind a 4 GiB trunk on 8 GB) and 290 ms of routed experts, which no chain touches. The
chain uploads 174 MiB itself (the matrices the placer never sees) and holds 381 MiB of
state (the K/V, index-key and pooled-key mirrors, the DeltaNet state, the PLE ring).

**A long prompt layer by layer** (`q38cc_forward_lm`, `COLI_CUDA_CHAIN_LAYERWISE`). A
prompt chunk copies every layer's host pool experts into VRAM before that layer's experts
run (`q38cc_stage_from`), so a 4K-token prompt in 2048-row chunks copied each layer's pool
experts twice. Where every layer runs its experts in the frame and a chunk stages them, a
prompt of more chunks than one now runs layer by layer: each layer's chunks in order, its
copy waited for at its first chunk and the next staged layer's started after its last (on
the copy stream, beside the next frames), every row's streams kept on the device between
layers. Each layer's chunk is a frame waited for, so the K/V rows and the routes' books
come down a chunk at a time as before, and a chunk runs the same ops on the same rows.
RTX PRO 4000 (PCIe gen 4 x8), Qwen3.8-Flash-Next IQ2_XS with the host pool, prompts of
1K / 4K tokens: 321.3 / 309.0 -> 321.2 / 343.0 tok/s, the decode the same (43.6 tok/s).
The Vulkan chain does the same (`q38c_forward_lm`, `COLI_VK_CHAIN_LAYERWISE`). A prompt longer
than a segment (8192 rows) runs a segment at a time, so the rows' streams on the device stay
bounded. The chain's VRAM reserve (`q38cc_reserve_bytes`) counts a segment's streams, a
verify's copies of the DeltaNet state and the routed experts' scratch of a prompt chunk: with
2048-row chunks it kept 3.21 GiB where the chain used 3.34-3.51, a verify's copies were refused
and every verify ran on the CPU (decode 43.6 -> 20.4 tok/s in such a run).

**A short prompt's pooled experts on the CPU** (`q38cc_pc_take`, `COLI_CUDA_CHAIN_POOL_CPU_ROWS`).
The staging copies every pooled expert of a layer, routed or not: Qwen3.8-Flash-Next IQ2_XS
on an RTX PRO 4000 copied 18 GB a chunk (1.8 s at 11.8 GB/s) for a prompt of 76 tokens as for
one of 2048, while a 452-token prompt routes about 1,600 distinct pooled experts, 5.5 rows each.
A prompt of one chunk now takes the decode table where that pays: the card computes its
residents, the CPU the pooled slots grouped by expert (`q38cc_pool_groups`: an expert's rows
through its matrices together, eight output rows at a time where the type has the kernel, the
decode step's bits per slot), as a decode step's hybrid layers do. Where it pays is measured: at
the pool's start a 256 MiB copy times the bus and the grouped kernel on four layers' pooled
experts times a slot; a prompt goes to the CPU where its estimate (rows x top-k x layers x the
pool's share of the routes x the time a slot) is at most 1.5 times the copy of what a chunk
stages; after the first prompt the books' share and the prompts' own time a slot replace the
history's and the probe's. The probe reads high (53 us a slot against 35-44 in the prompts) and
the history's share too (12.6 % against about 5 %), so a session's first prompt of 700 to 2048
rows stages as before and the next ones take the CPU. Measured, the served bench (the second of
two fresh prompts):

| prompt tokens | 76 | 452 | 1012 | 1512 | 1912 | 2612 (staged both) |
|---|---|---|---|---|---|---|
| staged, tok/s | 42.7 | 213-215 | 357-367 | 412 | 418 | 392 |
| on the CPU, tok/s | 206-211 | 480-491 | 500-518 | 437 | 433-439 | 404 |

The index keys of an attention layer now come down in one copy over the rows: a copy a row
filled the driver's queue on a 1912-row prompt while a hybrid layer held the stream, and the
host blocked there before serving it; the staged 2612-token prompt gains 3 % from it.

`tests/test_qwen38_cuda_chain.c` (`make qwen38-cuda-chain-check`, in CI beside
`qwen38-dn-gpu-check`) runs the tiny FP8 fixture's oracle on the fake tier with the
chain's ops from the fake's host-side table: the chain on (8/8 tokens, cosine 0.99998), a
frame that fails mid-run (the state rebuilt on the CPU, the run finishing there within
the limits), and the per-matrix path. `tests/test_cuda_chain.cu` checks the QSA and PLE
kernels on a real card against their references.

#### More than one card (`COLI_GPUS=0,1`)

With two cards the tier used to place the trunk across both, the chain's reserve landed on the second
and the chain stayed off: 2x L4 (23 GB each) with Qwen4-35B-A3B UD-Q4_K_XL decoded at 3.8-4.2 tok/s.
Now the chain's offer puts every trunk tensor the placer would spread on the card with the most room
(`qt_trunk_together`), the chain runs there, and the experts fill both cards. A layer's slots whose
expert sits on the other card (`dm_res` 4) are computed on that card:

- a decode step's and a prompt chunk's in the frame (`COLI_CUDA_CHAIN_PEER_COPY`, on): the chain's
  card copies the layer's rows and routes to the other card (`cc_peer_copy`, the direct path where a
  1 MiB test copy each way arrives exact, else through the host), the other card runs its experts'
  parts 1 with a table of its own, and copies their rows of down's output back (a prompt chunk's put in
  slot order first, `moe_rows_out`). The chain's card runs its own experts meanwhile, then sums every
  slot in rank order (`moe_merge` and the sum with both cards' table, or `moe_join_peers`): one card's
  sum of the same rows, so its bits (`tests/test_cuda_chain.cu`, *moe on two cards*);
- with `COLI_CUDA_CHAIN_PEER_COPY=0`, through the host's step: the tier's call on that card, a decode
  step's slots in groups of 32 each with its own row (`qt_issue_rows`), a prompt chunk's grouped by
  expert (`qt_peer_group`).

There is no host pool with more than one card: the experts the cards leave are the CPU's.
`COLI_CUDA_CHAIN_PEER=0` refuses the chain on more than one card, as before. Measured on 2x L4, the
same model (greedy, 256 tokens of an essay; a 5,849-token prompt, 128 tokens):

| | one card, before | one card | two cards, before | two cards |
|---|---|---|---|---|
| decode, tok/s | 51.3 | 53.0 | 3.8 | 60.7 |
| 5,849-token prompt, first token | 2.8 s | 2.7 s | | 4.4 s |

The long prompt on two cards goes chunk by chunk (one card chunk by chunk: 4.5 s); one card's
layer by layer path does not take the other card's slots yet.

#### Experimental SYCL two-card decode

Qwen4 GGUF checkpoints use the `qwen38` engine. These switches opt into
a two-device path for decode and verification steps of at most eight rows.
The existing path handles larger prompt chunks. The CUDA measurements
above do not describe the SYCL path.

Select exactly two devices in order. With `COLI_SYCL_PEER_CONTEXT=1`,
the backend must open both in a shared Level Zero context with peer access
in both directions. The current backend restricts this to eligible Arc Pro
B60 pairs. Both must report free memory directly. A backend estimate
cannot account for other applications and disables this split. Use
automatic placement. The trunk must fit on the first selected card and
both expert shares must fit their respective arenas.

| Environment setting | Expert placement |
| --- | --- |
| Neither split setting | Ordinary multi-device execution through the host |
| `COLI_SYCL_CHAIN_SPLIT=1` | Even expert indices on the first card and odd indices on the second |
| `COLI_SYCL_CHAIN_SPLIT_REST=1` | Fill the first card's available slots in initial tier priority order and put the rest on the second |
| `COLI_SYCL_CHAIN_SPLIT=0` | Disable both experiments |

REST takes precedence when both are enabled. Its initial order uses the
tier's heat file when available, otherwise it cycles through layers for
each expert index. Later heat updates cannot move these homes. The two
arenas charge the largest padded GGUF slot and retain 64 MiB per device
for split buffers after the tier's normal deductions. A second card with
no assigned experts, an incomplete fit or an unavailable shared context
leaves the ordinary path in use. Disabling `COLI_SYCL_CHAIN_PEER`,
`COLI_SYCL_CHAIN_PEER_COPY` or `COLI_SYCL_P2P` also disables the experiment.
The registry's CUDA spelling takes precedence if both spellings are set.

The first card sends the inputs and expert indices. Each card computes
its own experts. The first card imports only the remote slots into its
intermediate buffer before applying the existing rank-ordered weighted
sum. Queue events order copies, input reuse and the join. The transfer
implementation and measured bandwidth depend on the driver.

To check the implementation, build `make -C c SYCL=1 sycl_chain_test`.
On a reserved pair, run `COLI_SYCL_PEER_CONTEXT=1 c/sycl_chain_test --device A,B`
with the two ordinals substituted. Require the two-card merge comparison
to run and pass. A skipped case provides no evidence. For an engine trial,
record the ordered devices, both arena counts, the selected mode and a
positive `peer row merges submitted` count. Check completion and compare
token IDs with a fixed reference before reporting performance. The count
records submissions, so a failed run or a fallback cannot establish a
successful split. No throughput or quality result is claimed here.


### The trunk on the CPU: int8 rows

Without a GPU the same trunk is the decode's floor: 8 GiB of BF16 read on
every token, multiplied by a scalar loop. Since 1.12.1 the engine keeps the
trunk on the CPU as **int8 rows with one scale per row** (the format the
tier uploads, so GPU or not the rows are the same bytes), releases the BF16
copy once the rows exist, and multiplies with the integer kernels of
`idot.h`: the activation is quantized to int8 once per row and meets the
weights with maddubs (SSSE3 / AVX2), vpdpbusd (AVX-512 VNNI) or NEON dot products.
Decode and prefill take this path. Every matrix of at least
`Q38_TRUNK_MIN_KB` (default 1 MiB) is in; the small ones stay BF16 because
they cost nothing either way. `Q38_TRUNK_CPU_INT8=0` keeps the BF16 rows and
the f32 kernel, the numeric reference.

The routed experts stay e4m3 with their 128 x 128 block scales, but the
kernel decodes eight bytes at a time in registers and multiplies with FMA
(`q38_matmul_fp8_vec`); the block scale still applies once per block and the
blocks still add in double, so it differs from the table kernel only by the
float summation order inside a block. For a batch of prefill rows the block
is decoded once and every row runs through it. `Q38_FP8_KERNEL=scalar`
restores the table kernel.

**Measured** on the released Qwen3.8-Flash-Next-FP8, a 16-core server shared
with a training job, `OMP_NUM_THREADS=8`, RAM LRU cap 96 per layer, 100
generated tokens, `COLI_TIMERS=1` decode bank:

| | BF16 trunk, table FP8 (1.12.0) | BF16 trunk, vector FP8 | int8 trunk, vector FP8 (default) |
|---|---:|---:|---:|
| decode, tok/s | 0.61 | 0.77 | **1.42** |
| resident-mm (dense trunk), ms/token | 434 | 437 | 85 |
| lm-head, ms/token | 76 | 79 | 13 |
| routed-expert GEMV, ms/token | 388 | 154 | 140 |
| shared-expert, ms/token | 43 | 44 | 15 |
| expert-read (page cache), ms/token | 156 | 155 | 140 |
| peak RSS, GB | 32.2 | 32.2 | 28.5 |

The middle column reproduces the first's text byte for byte over the 100
tokens: the vector kernel is a faster way to compute the same thing. The
int8 trunk is a quantization, and its cost is measured as perplexity, not
assumed. Teacher-forced NLL on four 512-token chunks of the repository
docs (8 prompt tokens, 504 scored), same machine:

| chunk | BF16 trunk | int8 trunk | BF16 trunk, vector FP8 |
|---|---:|---:|---:|
| 0 | 1.4527 | 1.4416 | 1.4527 |
| 1 | 2.4594 | 2.4544 | |
| 2 | 2.3845 | 2.3929 | |
| 3 | 2.7463 | 2.7753 | |
| mean nats/token | 2.2607 | 2.2661 | |

+0.24% nats, about +0.5% perplexity, two chunks lower and two higher: the
per-row int8 error is noise at this size. The vector FP8 kernel alone
reproduces the BF16 run to four decimals.

Prefill takes the same paths, and it is where the scalar BF16 loop hurt
most. The 512-token chunk 0 as a prompt, one generated token:

| | BF16 trunk, table FP8 | int8 trunk, vector FP8 |
|---|---:|---:|
| wall, 512 prompt tokens | 495 s | 149 s |
| resident-mm | 205 s | 12 s |
| routed-expert GEMV | 172 s | 34 s |
| shared-expert | 15.5 s | 1.8 s |
| expert-read | 28 s | 26 s |

The trunk quantization takes 3.3 s at load for the 553 matrices and the
RSS after load grows by 0.6 GB while the int8 rows and the BF16 copy
coexist; once the BF16 is released the peak RSS of a run is 3.7 GB lower.

## Performance telemetry

Every served request reports its own routed-expert cache hit rate; persistent
engine counters are differenced at request boundaries rather than exposed as a
cumulative percentage. `DONE` decode throughput is based on completed
inter-token intervals: the first token comes from prefill, so a one-token reply
correctly reports zero decode tok/s instead of an artificial near-infinite rate.
The request wall time, prompt/completion counts, expert read/wait/matmul time,
sequence-mixer time, LM-head time and actual forward count are emitted through
the shared `PROF` frame consumed by `tools/datapoint.py`.

Set `COLI_TIMERS=1` for the finer Qwen-specific breakdown on stderr: expert
reads, FP8 expansion, routed and shared experts, resident matmuls, DeltaNet, QSA
indexing, QSA attention, PLE and the LM head. Architecture-phase times overlap
the resident-matmul counter by design; expert disk service also overlaps the
synchronous miss-wait value in `PROF`.

## Correctness gate

The tiny oracle is generated from the `Qwen4ExpForCausalLM` class in
`transformers==5.16.1`, the first release that exports the Qwen4-Exp text
class:

```sh
python -m pip install -r c/tools/requirements-qwen38-tiny.txt
make -C c qwen38-tiny-check
```

It exercises Gated DeltaNet, sparse QSA above its token budget, PLE, four gated
residual streams, routed and shared experts, prefill, cached decode, and LRU
eviction. The gate checks both greedy token IDs and the final upstream logit
vector, and runs both native-BF16 and expanded-FP32 resident modes at cache
capacities one and four. CI repeats the capacity-one path under ASan and UBSan
and verifies that a config/tensor shape disagreement is refused.
`make -C c qwen38-tiny-int4-check` gates the optional int4-g64 experts (see
[Routed experts as int4-g64](#routed-experts-as-int4-g64)), and
`make -C c qwen38-tiny-mtp-check` the MTP head (see
[Speculative decoding with the MTP head](#speculative-decoding-with-the-mtp-head)).

## Supported checkpoint layouts

The released multimodal checkpoint stores text tensors below
`model.language_model`; the standalone upstream text class stores them below
`model`. Both prefixes are accepted. Routed experts may be the official
per-expert block-FP8 matrices or the fused BF16 tensors emitted by the upstream
text class. `Q38_NATIVE_FP8=0` restores the former expanded-FP32 expert cache for
numerical/performance A/Bs; `Q38_NATIVE_BF16=0` does the same for resident and
routed BF16 matrices. Other model types, unsupported scale encodings, and
incompatible tensor shapes fail during load.

`Q38_PREFILL_BATCH=0` restores row-at-a-time prompt execution for controlled
A/B diagnosis. It does not change the single-token decode path.

The weights remain covered by the Qwen Community License 1.0 in the downloaded
checkpoint. They are not redistributed by Colibri.

## Vision

The released checkpoint is multimodal and the engine already reads its
`model.language_model` prefix, so the vision tensors are present and reachable.
The tower and gateway image path are implemented; their checks are described
below. Image preprocessing is checked with `tools/qwen38_image.py`, pinned
against the official `Qwen2VLImageProcessor` in `tests/test_qwen38_image.py`.

```
python3 tests/test_qwen38_image.py --config <model>/preprocessor_config.json
```

Neither needs the weights. The reference processor is built from
`preprocessor_config.json` alone, which is 390 bytes, so the preprocessing can be
developed and verified without the 185 GB.

Measured against it on eight shapes: **geometry and patch order identical**, and
pixels bit-identical wherever no resampling happens (0.0000 on 256x256 and
640x480), 0.0157 worst case where it does, which is Pillow's bicubic against
torchvision's. A wrong patch order would show as a discrepancy near 1, not 0.01.

Two things differ from GLM-5.3's tower and are the reason this is its own file:

**The resolution is dynamic.** GLM-5.3 fits everything onto a 448 canvas and
pads. Qwen keeps the aspect ratio and picks a canvas whose *area* falls inside
`[shortest_edge, longest_edge]`, so there is no padding but the token count
depends on the image. A 1080p photo becomes **2040 tokens**, which on a
disk-streaming engine is a prefill nobody will sit through -- the same reason
`GLM53_MAX_IMAGE_TOKENS` exists, and `preprocess(max_tokens=...)` is the same
lever here. It shrinks rather than crops: what is lost is detail, not pieces.

**Normalisation is 0.5/0.5**, not the CLIP constants.

### The tower

`qwen38_vision.h` implements it: 27 blocks, hidden 1152, 16 heads, patch 16,
spatial merge 2, projecting to 2560. Verified against the upstream
`Qwen4ExpVisionModel`, again without the checkpoint -- the fixture is a 240 kB
tower with random weights:

```
make -C c qwen38-vision-check
```

Two findings from building it are worth carrying, because both were invisible
until an oracle was there to see them.

**The merger uses a different GELU from the blocks.** The blocks take
`ACT2FN[hidden_act]`, which is `gelu_pytorch_tanh` here; the merger instantiates
`nn.GELU()`, the exact erf one. Using one for both matches to 4.6e-3 -- close
enough to look right and far enough to move the image tokens.

**A fixture can be too weak to test what it claims to.** The first version scaled
the random weights to 0.05, which makes the q.k products so small that softmax
comes out essentially uniform: attention degenerates into the mean of the values
and stops depending on the scores. A tower with **no RoPE at all** passed that
fixture. At 0.6 the scores have a real range, and the four negative controls
(rope off, wrong GELU, raster patch order, flat position interpolation) all fail
as they should.

The tolerance is measured, not chosen: the reference in float32 differs from
itself in float64 by 1.83e-4 on these activations, so a gap of that order is the
arithmetic rather than a defect, and the threshold sits between it and the
4.6e-3 the real bug produced.

### Wired up

Images work end to end. Send an OpenAI `image_url` part with a base64 data URI
(a local path is accepted only under `COLI_IMAGE_ROOT`, see
`docs/ENVIRONMENT.md`; `coli chat` reads a pasted path itself and sends the
data URI); the gateway preprocesses it, replaces the part with
`<|vision_start|>` + N x `<|image_pad|>` + `<|vision_end|>`, and hands the patches
to the engine in an `IMAGE` frame ahead of the `SUBMIT` they belong to. The engine
runs the tower once and substitutes its output for the embedding of each
placeholder.

N is not a constant. The resolution is dynamic, so the placeholder count comes
from the grid the preprocessor chose, and the engine **refuses** a request where
the prompt and the grid disagree rather than guessing which vectors go where.
`Q38_MAX_IMAGE_TOKENS` caps it, 2048 unless set: a 1920 x 1080 picture (2040 tokens) goes whole, a larger
one is shrunk to fit, not cropped.

```
make -C c qwen38-vision-serve-check
```

That gate does not check the model answers -- with random weights it would answer
regardless, and would answer identically while ignoring the picture entirely. It
checks that **two different images produce two different answers**, which is the
only question a random fixture can answer honestly, and the one that catches the
likeliest defect: patches loaded, tower run, result dropped somewhere between the
merger and the embeddings. It also checks the refusals, since accepting a wrong
image is worse than refusing it.

Remote URLs are refused rather than fetched, as elsewhere: a request should not
make the server open a connection of the sender's choosing.

One image per request for now -- the engine holds a single pending image, and a
second arriving before its `SUBMIT` drops the first and says so.

### Positions and the mmproj

**An image moves the positions.** transformers gives a prompt with a picture
three position axes (`get_rope_index`): the placeholders take their row and
column in the merged grid, and the text after the picture resumes at
`start + max(grid)` rather than after all of them, so every later token sits
`rope_delta` places from its index. The rotary frequencies are split between
the axes by `rope_parameters.mrope_section` (`[11, 11, 10]` unless the config
names one), interleaved. The engine now does the same: `q38_vision_attach`
computes the three positions once per image, and every rotation of a layer --
the queries and keys, the QSA indexer's, its pooled keys at their block's first
row -- reads them. Before, the placeholders took 1D positions; a random fixture
answers regardless, so `qwen38-vision-serve-check` could not see it.

```
make -C c qwen4-vl-tiny-check
```

holds the engine to `Qwen4MoeForConditionalGeneration` token for token with one
image (4 x 8 patches): 16/16, cosine 1.0 on the last logits. The generator also
runs transformers with 1D positions and refuses the fixture unless the tokens
differ (11/16 match), so an engine without M-RoPE fails `ref.json`: this
engine with its positions forced to 1D gives transformers' 1D tokens, 11/16.

What it costs and changes:

- **Without an image nothing changes**: no positions are attached and the text
  path is the one it was, bit for bit.
- **With an image the forward runs on the CPU.** The Vulkan and CUDA chains
  compute their rotation angles from one position, so a prompt with an image
  takes each chain's CPU step (`q38c_cpu_step`, `q38cc_cpu_step`) until the image
  is detached. Slower, the same numbers as the CPU.
- **No drafts beside an image.** The MTP head and DFlash rotate with one
  position; with an image attached they draft nothing, the lookup drafter
  stays.
- **`KV_SLOTS` > 1 refuses an image** (`BAD_IMAGE`): the positions belong to one
  conversation.
- **Qwen3.8 changes too**: its images now take the positions transformers gives
  them, so its answers about a picture differ from before this change.

**The tower from an mmproj.** llama.cpp ships Qwen4's tower as its own GGUF
(`mmproj-*.gguf`, projector `qwen3vl_merger`, tensors `v.*` and `mm.0`/`mm.2`).
`coli import` links one found next to the model (or named with `--mmproj`) for
`qwen4exp` and `qwen4moe`, and writes `vision_config`, `image_token_id` (the
vocabulary's `<|image_pad|>`) and the M-RoPE sections (the GGUF's
`rope.dimension_sections`) into `config.json`. A tower with deepstack mergers
(Qwen3-VL's) is refused; one whose rows are not the model's width, a vocabulary
without `<|image_pad|>` or sections that do not cover the rotary dimensions leave
the tower out with a warning, and the directory serves text. The engine opens
the file `gguf.json` names, or the one `Q38_MMPROJ` names (`0`: none), and reads
the tower's tensors from it in place of the checkpoint's; the patch embedding's
two frames (`v.patch_embd.weight` and `.weight.1`) become the checkpoint's one
kernel. The tower stays resident in F32: Qwen4-35B-A3B's (27 blocks of 1152 and
a 2048-wide merger, ~447M weights) adds about 1.8 GB of RAM and its load time to
every run that links it, so a text-only run sets `Q38_VISION=0` or
`Q38_MMPROJ=0`. `qwen4-vl-tiny-check` runs the fixture both ways: the tower from the
checkpoint, and a copy of the checkpoint without it plus the same tower written
as an mmproj.

## Calibrating Metal keep-alive on Apple Silicon

Qwen4 can use a second Metal queue to keep the GPU active during decode. This uses the technique described by [Michele Piperno](https://github.com/JustVugg/colibri/issues/2426#issuecomment-7677124278). The normal engine default is off. `Q38_METAL_KEEPALIVE_MS` accepts an idle window of 1–1000 milliseconds. After that window the worker sleeps until the next decode submission.

Build `qwen38` with `make -C c qwen38 METAL=1`. For energy measurements supply the optional macmon executable (its JSON pipe reports CPU and GPU watts). From the repository root:

```sh
python3 c/tools/qwen4_mac_calibrate.py --model "$MODEL" --cap 22 --priority energy
python3 c/tools/qwen4_mac_calibrate.py --model "$MODEL" --cap 22 --priority speed --run prompt.txt
```

Use the cache cap appropriate to your model and memory budget. The first call runs 18 fresh greedy 160-token decodes in six rounds, one for each ordering of standard Metal, polled wait and 200 ms keep-alive. It checks matching output hashes before saving the measurements. The balanced priority selects [Michele Piperno’s polled wait](https://github.com/JustVugg/colibri/discussions/208#discussioncomment-20477427) (3000 µs window, 25 µs step, keep-alive off). Use `--priority balanced` to run it. The speed policy maximizes median decode tok/s. The energy policy minimizes median CPU-plus-GPU joules per output token and uses standard Metal if power coverage is insufficient. Supply `--meter /path/to/macmon` for a non-default installation.

Profiles live in `~/Library/Caches/colibri/qwen4-metal`. The key includes the Mac identity, OS version, engine and GGUF file metadata, model configuration, thread and engine tuning settings, cache cap and meter. Selecting a different priority reuses the saved trials. Use `--refresh` to replace the measurements or `--cache` to select a different local cache directory.
