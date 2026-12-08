# Amazon Ergo

Amazon's Ergo (`Amazon-FMR/Ergo`, 1.1T parameters, 55B active a token) runs on
`ergo`, an engine of its own that reads the released MXFP4 checkpoint (626 GB) as
it is: no conversion step.

## The model

64 layers, hidden size 8192, a vocabulary of 262,144.

- **Attention.** GQA, 64 query heads over 8 KV heads of 128, one fused `[Q | K | V]`
  projection, an RMSNorm per head on q and k. Every fourth layer (3, 7, ..., 63)
  attends to the whole context with no position embedding at all; the others see the
  last 512 positions, themselves included, with RoPE (theta 1e6) on interleaved pairs
  `(x[2i], x[2i+1])`, the angles in double.
- **Sandwich norms and residual gates.** Each branch has an RMSNorm before and after
  it, and joins the residual stream through a gate per channel:
  `sig(w) * branch + sqrt(1 + sig(w)) * exp(-softplus(w) / 2) * residual`.
- **MLPs.** `relu(x)^2`, not gated. Layer 0 is dense (32,768). Layers 1 to 63 route
  each token to 8 of 256 experts (4,096) and through a shared expert (8,192); every
  expert's output and the shared one go through an RMSNorm of their own before the sum.
- **Router.** Sigmoid scores; a bias picks the top 8 but does not weigh them; the 8
  scores are renormalised and scaled by sqrt(8).
- **Norms.** `rms_norm_eps` is 1e-12.

## The checkpoint as it is

| tensors | dtype | layout |
|---|---|---|
| `tok_embeddings` | F32 | `[262144, 8192]`, 8 GiB: the engine reads a row a token from disk |
| `output` (the head), `wqkv`, `wo`, the layer-0 MLP | BF16 | `[out, in]` |
| `gate_kernel` (router), `shared_up_proj`, `shared_down_proj` | BF16 | stored `(in, out)`, transposed at load |
| norms, `*_residual.scale`, `router_bias`, the expert output norms | F32 | |
| `up_proj` + `up_proj_scale`, `down_proj` + `down_proj_scale` | U8 | MXFP4: one tensor a projection for a layer's 256 experts |

The experts' MXFP4 layout was checked on the release, layer 1, expert 0, against the
same expert in `Ergo-bf16`: rows are outputs, the low nibble is the even input, one
e8m0 byte per 32 inputs (`2^(s - 127)`). Decoded that way, both projections are within
the MXFP4 grid of the BF16 weights (relative L2 0.11 and 0.12, correlation 0.993); with
the nibbles swapped they are not (1.31 and 1.41). An expert is four reads (codes and
scales of each projection), 34 MiB.

## Verified

`make ergo-tiny-check` (`tests/ergo_tiny_harness.py`): a tiny Ergo in the release's
layout (`tools/make_ergo_tiny.py`: 4 layers, the last one global, a window of 8,
16 experts top 4), against the tokens of transformers' own Ergo code
(`tools/make_ergo_ref.py`, `models/ergo/modeling_ergo.py` pinned by SHA-256; it loads
the fixture through the library's own conversion for `ergo`, the renames and the
transposes). Greedy and teacher-forced tokens, the same tokens from the native BF16
dense path, an expert cache that evicts at every layer and prefill blocks of 3 and 1,
bit-identical logits across block sizes, and a corrupted expert scale that must change
the output.

The reference's margins are checked when it is made: logits at least 1.15 apart at
every emitted position, the router's top-k boundary at least 2.8e-4 apart at every
token and layer.

## The real checkpoint

`tools/ergo_real_check.py` holds the engine to transformers' Ergo on the release's own
first shards (the embedding, the head and layers 0 to 3: the dense layer, two sliding MoE
layers and the first global one), maintainer-run: transformers builds the truncated model on
the meta device and loads each non-expert weight under the name its own conversion rules for
`ergo` give it; the experts are dequantized when routed (256 of a layer are 68 GB at f32).
13 prompt tokens:

| `ERGO_DENSE_BITS` | argmax | max logit difference | of the logit range | max KL |
|---|---|---|---|---|
| 0 (BF16 as released) | 13/13 | 2.7e-05 | 7.1e-07 | 2.3e-11 |
| 8 (int8 per row, the default) | 13/13 | 0.71 | 1.9e-02 | 6.6e-03 |

## The tokenizer

Ergo's `tokenizer.json` is a SentencePiece-style BPE: a Replace normalizer turns spaces
into U+2581, there is no pre-tokenizer (the text between two added tokens is one word),
the merges run over characters, and a character the vocabulary lacks becomes its bytes'
`<0xXX>` tokens. Control tokens (`<ctrl0>` ... `<ctrl100>`, `<bos>`, `<eos>`) are matched on
the raw text, the runs of U+2581, newlines and tabs and the HTML tags after the normalizer.
`tok.h` reads that shape (`spm`): the merges by a heap, so a long paragraph is O(n log n).
On Ergo's own `tokenizer.json` against HF on 79 strings (multilingual, emoji, code, control
tokens, space runs, a 2,000-word span): 79/79 identical, every one decoded back.
`tests/test_tok_spm.c` keeps it on a tiny tokenizer of the same shape
(`tools/make_spm_tok_fixture.py`).

## A GGUF

`coli import` (tools/gguf_import.py) reads llama.cpp's `ergo` GGUFs in place (link mode): the
names map onto the release's (st_gguf.h), the dense matrices stay in their ggml blocks (Q8_0 on
the file below), the embedding's row is dequantized as it is read, and each layer's experts are
read as the file has them, in whatever type the layer has (IQ2_XXS beside IQ1_M). Two things
differ from the release and are handled:

- **The residual gates come folded.** llama.cpp's converter multiplies the norm after each
  branch by sig(w) and stores the residual's scale sqrt(1 + sig(w)) * exp(-softplus(w) / 2) as
  the tensor; checked against the release on layer 0, within 4e-7. The importer writes
  `"residual_gates": "folded"` and the engine then takes the branch's gate as 1 and the scale
  as it is.
- **The tokenizer carries no merges**, only the pieces' scores (llama.cpp's SentencePiece
  form), and writes the release's normalized added tokens as NORMAL. The importer rebuilds the
  merges as HF's SentencePieceExtractor does (every split of a piece into two pieces, by the
  piece's score: the 549,662 merges of the release's tokenizer.json, in its order) and the
  added tokens from their place (the ids before `<0x00>`): 73/73 strings identical to HF on the
  release's tokenizer.json.

Measured on gpu (RTX PRO 4000 box, 62 GB RAM, the CPU only), HumanjavaEnterprises'
IQ2_XXS-onecard (285 GB: Q8_0 dense, IQ2_XXS and IQ1_M experts), 24 expert slots a layer,
cold: "What is the capital of Italy? Answer in one sentence." with thinking off answered
"The capital of Italy is Rome." and stopped on `<ctrl100>`; prompt 61 tokens in 30 s, 0.75
tok/s, 44.7 GB of RSS.

### antirez's DwarfStar GGUF

[antirez/ergo-gguf](https://huggingface.co/antirez/ergo-gguf) is one 368 GB file for DwarfStar:
calibrated IQ2_XXS up and Q2_K down projections for the routed experts, everything else as
released (BF16 matrices, F32 norms and embedding), its data aligned to 16 KiB, and the 2,048
experts its calibration found hottest listed in its metadata (`ergo.expert_preload_order`,
layer * 256 + expert). `coli import` reads it in place too. Checked against the release's own
bytes (layer 1):

- **Its own names** for the same tensors (`post_attn_norm`, `attn_residual`, `ffn_exp_norm`,
  `exp_probs_b.weight`, ...), in the same orientation as llama.cpp's: the shared expert's rows
  are the release's columns, the router's too.
- **The residual gates as released**, not folded (`attn_residual` bit for bit the release's
  `post_attention_residual.scale`): the importer leaves `residual_gates` out.
- **The layer kinds as a period** (`ergo.attention.global_period`, 4) instead of a pattern.
- **The tokenizer** typed `bpe` with Ergo's pre-tokenizer and its 549,662 merges: read as the
  SentencePiece form, it is the release's tokenizer.json (vocab, merges, the 249 added tokens).
- **The preload order** goes into the imported config; the engine reads those experts into its
  RAM slots before the first request (`ERGO_PRELOAD`).

## The card

With `COLI_CUDA=1`:

- **The dense part on the card.** Each layer's attention and shared expert, then the dense MLP
  and the head, at int8 (about 21 GB), their host copies dropped so that RAM goes to the experts.
- **The CUDA expert tier** in what the dense part leaves (`ERGO_CUDA_EXPERTS`): whole experts in
  the GGUF's blocks, the calibrated order first. A step's experts the card holds run there; of
  the others, a share is copied over the bus through a ring of slots and computed by a thread of
  its own while the CPU computes the rest, the share following which side waited. The RAM slots
  come from one allocation page-locked at startup.
- **The next layer's experts read ahead** during a decode step (`ERGO_PREFETCH`): the next MoE
  layer's router scores the residual and its likely experts start reading once the layer's own
  reads are done; about 70% of them are routed.

antirez's GGUF on gpu (RTX PRO 4000, PCIe 4.0 x8, 62 GB RAM, NVMe RAID), 36 RAM slots a layer,
"Write a short story, about 150 words, ..." with thinking off, 160 tokens:

| configuration | prompt (73 tokens) | decode | RAM |
|---|---|---|---|
| CPU only | 69.5 s | 0.72 tok/s | 48.4 GB (24 slots) |
| dense part on the card | 46.1 s | 1.13 tok/s | 43.2 GB |
| + CUDA expert tier (streamed share) | 36.5 s | 1.19 tok/s | 43.3 GB |

The same story in each (greedy). At this size the decode is the experts': about 9.9 GB of them
a token, through RAM slots that hold 14% of them, a 15 GB/s disk and an x8 bus.

## Variables

See [ENVIRONMENT.md](ENVIRONMENT.md#ergo-engine-ergo).
