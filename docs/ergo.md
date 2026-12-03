# Ergo (Amazon)

Amazon's Ergo, a 1.1T mixture-of-experts language model (about 55B active):

| | |
|---|---|
| layers | 64: the first dense, 63 MoE; three of every four attend to a window of 512, every fourth to everything |
| attention | 64 query heads, 8 KV heads of 128 |
| routed experts | 256 per layer, top-8, plus a shared expert |
| context | 1,048,576 positions |
| on disk | about 626 GB (`Amazon-FMR/Ergo`, MXFP4) |
| experts per token (cold) | 8 x 63 layers x 35.7 MB = about 18 GB |

The MXFP4 release is read as it is, **no conversion**:

- **routed experts** are MXFP4 (e2m1 values two per byte, one e8m0 scale per 32
  columns), stacked per layer: `up_proj` [256, 4096, 8192] and `down_proj`
  [256, 8192, 4096] with their scale tensors. An expert is its four slices,
  35,651,584 bytes (4.25 bits a weight), read on a miss (`O_DIRECT` by default)
  into a per-layer LRU cache.
- **dense weights** stay as released: BF16 for the fused qkv and output projections,
  the layer-0 MLP, the shared experts, the routers and the head (about 43 GB), F32
  for the norms, the residual gates and the per-expert output norms.
- **the F32 embedding table** (8.6 GB) is never loaded: a token's row is read from
  disk when it is needed.

The other releases are not read: `Amazon-FMR/Ergo-bf16` (2.2 TB) is what the MXFP4
reading is checked against, `Amazon-FMR/Ergo-mxfp8` has another expert format, and
the `Amazon-FMR/Ergo-dspark` draft model (speculative decoding) is not supported yet.

## Running it

```sh
hf download Amazon-FMR/Ergo --local-dir ~/Models/Ergo
make -C c ergo
coli chat --model ~/Models/Ergo --ram 48
```

`coli chat`, `coli serve` and `coli web` size the expert cache from the resource plan
when `--cap` is omitted; `--ram N` gives it a budget. With the dense weights as
released the trunk alone is 43 GB, so on a 64 GB machine set `ERGO_DENSE_BITS=8`
(int8 per row, 21.9 GB, not exact) and leave the rest to the cache. The standalone
engine takes the cache (experts per layer) as its first argument, and never goes below
one routing step (8):

```sh
SNAP=~/Models/Ergo SERVE=1 ./c/ergo 16                     # the SERVE protocol
./c/ergo ~/Models/Ergo --prompt "Hello" --ngen 64 --cap 16  # one prompt, by hand
```

Text only: the engine serves one request at a time, with no pictures, no grammars and
no logprobs.

## What the engine implements

Each piece mirrors transformers' `models/ergo/modular_ergo.py`:

- **attention**: grouped-query, with an RMSNorm per head on q and k. The window
  layers use interleaved RoPE (pairs 2i, 2i+1) and keep a ring of 512 positions; the
  global layers have no position embedding, and only the 16 of them grow with the
  context.
- **sandwich norms**: an RMSNorm before and after each branch, and the branch joins
  the residual through a learned gate per channel.
- **MLPs**: relu², two matrices (up, down), no gate, for the layer-0 MLP, the shared
  expert and every routed expert.
- **router**: sigmoid scores; `router_bias` chooses the experts but does not weigh
  them; the chosen scores are renormalized and scaled by `moe_routed_scaling_factor`.
- **expert output norm**: each route's output is RMS-normalized with its expert's own
  scale before the weighted sum; the shared expert has its own norm too.

The router and the shared expert's matrices are stored (in, out), as
`conversion_mapping.py` says; the engine transposes them at load. The tokenizer is
the release's `tokenizer.json`, a SentencePiece-style BPE read in C (`tok_spm.h`).

## Chat template

The gateway renders the release's `chat_template.jinja` by hand (held to it by
`tests/test_ergo_chat_template.py`): each turn is `Label<ctrl0>...<ctrl100>`, turns
joined by a newline, with the labels `System`, `User`, `Assistant` and `CodeExecutor`
(tool results). A request without a system message gets the template's default one.
Every assistant turn carries its reasoning block, `<ctrl1>reasoning<ctrl2>`, then the
answer and its calls, each `<ctrl3>{"name": ..., "arguments": {...}}<ctrl4>`; the tool
definitions go at the end of the first system turn, and tool results follow the
assistant turn in the order of its calls. Through the API, thinking is on unless the
request turns it off, as in the template: the cue ends in `<ctrl1>`, and with thinking
off in `<ctrl1><ctrl2>`. The gateway reads `<ctrl1>` / `<ctrl2>` as the reasoning's
start and end, so `reasoning_content` comes back apart from the answer, and turns the
`<ctrl3>` blocks back into `tool_calls`. `coli chat` starts with thinking off, because
at under 1 tok/s the template's default reasoning is minutes of tokens before the
answer; `coli chat --think` turns it on.

## Correctness

`make -C c ergo-tiny-check` generates a tiny checkpoint (`tools/make_ergo_tiny.py`,
numpy, deterministic) stored exactly as the release stores its tensors, and compares
the engine with tokens from transformers 5.25.1's own `ErgoForCausalLM`
(`tools/make_ergo_ref.py`, which loads the fixture through transformers' conversion
mapping, not the engine's reading; `ref.json` is committed). `tests/ergo_tiny_harness.py`
checks greedy generation and teacher forcing at every position, token-exact, in every
exact configuration (native BF16, an expert cache that evicts at every layer, prefill
in blocks of 1 and 3, buffered reads), and that corrupting an expert scale or swapping
a layer's two residual gates changes the answer.

On the real release, `tools/ergo_real_check.py`:

| | result |
|---|---|
| MXFP4 experts decoded the engine's way, against `Ergo-bf16`'s tensors | cosine 0.993 (the swapped nibble order: about 0) |
| layer 0 on the real weights, against transformers' `ErgoModel` cut to one layer | relative error 1.8e-7 |

The tokenizer gives the same ids as Hugging Face's `tokenizers` on a 25-string corpus
with the release's `tokenizer.json` (`tools/check_tok_spm.py`).

## Measured

An i9-12900K with 64 GB of DDR4 (62 GB visible), one Samsung 990 Pro and an RTX 3090,
Linux, a 48 GB memory cap. 48 generated tokens; every speed comes with the prompt's
perplexity (`ERGO_PPL=1`), and the arms of each comparison ran interleaved (A B B A),
their outputs byte-identical.

| configuration | prose | code | math | chat |
|---|---|---|---|---|
| CPU only, `ERGO_DENSE_BITS=8 ERGO_CAP=10` | 0.33 tok/s | 0.28 | 0.31 | 0.33 |
| `CUDA=1` build, `COLI_CUDA=1 COLI_CUDA_DENSE_GB=20 ERGO_CUDA_DROP_HOST=1 ERGO_DENSE_BITS=8 ERGO_CAP=18`, `ERGO_OVERLAP=0` | 0.55 | 0.42 | 0.46 | 0.50 |
| the same, overlapped reads (`ERGO_OVERLAP=1`, `ERGO_READ_CHUNK_KB=4096`), `ERGO_EVICT=lru` | 0.68 | 0.52 | 0.58 | 0.62 |
| the same with the defaults (`ERGO_EVICT=lfu`) | 0.69 | 0.56 | 0.61 | 0.64 |
| the defaults + `COLI_MODEL_MIRROR` (17 of the 63 expert shards on a second NVMe) | 0.74 | | | |

The disk sets the speed: with 18 of a layer's 256 experts cached, 40-60% of routes are
read from the SSD, about 7 GB a token at the drive's 6.3 GB/s. The CUDA build puts the
int8 dense trunk on the card (`cu_dense.h`) and, with `ERGO_CUDA_DROP_HOST=1`, gives its
RAM to the expert cache. `ERGO_OVERLAP` reads a layer's missing experts while the cached
ones compute, in chunks queued expert by expert so each miss computes as it lands: it
hides about half of the read time (prose: 53 s of reads per 48 tokens down to 27 s).
What is left is the disk, and the matmuls run about 30% slower while the reads are in
flight (memory bandwidth); smaller chunks (1-2 MB) or fewer readers (4) do not change
that. Frequency-aware eviction keeps more of the hot experts: the hit rate rises most
where reuse is lowest (code 40.7% to 46.1%). A copy of some shards on a second drive
(`COLI_MODEL_MIRROR`) takes a share of their reads: 17 of 63 layers on the boot drive
served 19% of the bytes and gave +7% on prose.

The manifests behind the overlap, eviction and mirror rows, with every run:
[`ergo-overlap-2026-12-03`](experiments/ergo-overlap-2026-12-03/manifest.json),
[`ergo-evict-lfu-2026-12-03`](experiments/ergo-evict-lfu-2026-12-03/manifest.json),
[`ergo-model-mirror-2026-12-03`](experiments/ergo-model-mirror-2026-12-03/manifest.json).

## Environment

| Variable | Default | Effect |
|---|---|---|
| `ERGO_DENSE_BITS` | 0 | 0: dense weights as released (BF16), exact, about 43 GB. 8: int8 per row, 21.9 GB, not exact; the form the CUDA path takes. 32: f32, the oracle's configuration. |
| `ERGO_CAP` | 64 | Expert cache slots per layer when no argument gives one; never below one routing step. A slot is 35.7 MB. |
| `ERGO_CTX` / `CTX` | 8192 | Context the KV cache is sized for (capped by the checkpoint). |
| `ERGO_CHUNK` | 64 | Prompt tokens per prefill block. |
| `ERGO_DIRECT` | 1 | 0: buffered expert reads instead of `O_DIRECT`. |
| `ERGO_READ_THREADS` | 8 | Parallel expert reads per layer. |
| `ERGO_OVERLAP` | 1 | 1: read a layer's missing experts while the cached ones compute, each computing as it lands; bit-identical to 0. 0: all reads, then all matmuls. |
| `ERGO_READ_CHUNK_KB` | 4096 | Size of each read the reader pool queues (a multiple of 4); 0: one read per slice. |
| `ERGO_EVICT` | lfu | Which cached expert a miss replaces: `lfu` the lowest decayed routing count (`ERGO_EVICT_DECAY`, 0.95), `lru` the least recently used. Same output; lfu hits more (code 40.7% → 46.1% at cache 18). |
| `COLI_MODEL_MIRROR` | unset | Copies of the shards on other drives (st.h accepts only byte-identical ones; a copy of some shards is fine). Each O_DIRECT chunk the reader pool queues goes to the next drive of a weighted round-robin (`mirror_policy.h`; `COLI_DISK_WEIGHTS`, else a probe at start); buffered reads stay on the primary. The `[ergo MIRROR]` line counts the reads per drive. |
| `ERGO_IDOT` | 0 | 1: int8 activations for the expert matmuls (faster, not exact). |
| `ERGO_DIRS` | unset | Extra directories holding shards (multi-disk). |
| `ERGO_BOS` | 0 | 1: `<bos>` before a `--prompt` (the release adds none, and the chat format has none). |
| `ERGO_PPL` | 0 | 1: print the prompt's teacher-forced perplexity. |
| `ERGO_PREDICT` | 0 | Measurement: how many of each layer's routed experts its router, applied to the residual the layer receives (lag 0) and the next MoE layer's router on the same residual (lag 1), puts in its top 8/16/24 guesses. Changes no output. |
| `ERGO_LOGITS` | unset | Oracle: dump every prompt position's logits (f32) to this file. |
| `ERGO_TRACE` | unset | Oracle: dump the residual after the embedding and after every layer of the first block. |
| `ERGO_LAYERS` | unset | Checking aid: only the first N layers, then the head. |
| `COLI_CUDA` | 0 | 1, in a `make ergo CUDA=1` build: the dense matrices on the card (`cu_dense.h`), as far as `COLI_CUDA_DENSE_GB` goes; only f32 and int8 matrices go up, so set `ERGO_DENSE_BITS=8`. The routed experts stay in RAM and on disk. |
| `ERGO_CUDA_DROP_HOST` | 0 | With `COLI_CUDA=1`: free each dense matrix's host copy once the card holds it, so the RAM goes to the expert cache. Should the card turn a call down later, the matrix is read back from disk for the CPU (and a line says so). |
