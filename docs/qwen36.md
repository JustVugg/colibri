# Qwen3.6-35B-A3B on colibri

`c/qwen36.c` runs [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
(35B total / ~3B active, Apache 2.0) — a hybrid architecture: 25% Gated
Attention layers, 75% Gated DeltaNet (linear attention) layers, each followed
by a streamed MoE block (256 experts, top-8 + 1 shared). Dense weights stay
resident; routed experts stream from the container through an LRU + pinned
cache. Development notes live in `docs/qwen36-phase01.md` /
`qwen36-phase02.md`.

Architecture-identical checkpoints (same config geometry, e.g.
KAT-Coder-V2.5-Dev) run on this engine unchanged.

## Quickstart

Pre-converted containers (int4 experts, self-contained, ~23 GB):

```sh
# group-scaled int4 (gs64) — recommended, see "Which container" below
hf download Kreuzzelg/qwen36-35b-a3b-colibri-i4-gs64 --local-dir ~/Models/qwen36_i4_gs64

# per-row int4
hf download Kreuzzelg/qwen36-35b-a3b-colibri-i4 --local-dir ~/Models/qwen36_i4
```

or convert the original bf16 checkpoint yourself (~70 GB download):

```sh
python3 c/tools/convert_qwen36.py --repo Qwen/Qwen3.6-35B-A3B --out ~/Models/qwen36_i4_gs64 --gs 64
```

Build and chat:

```sh
make -C c qwen36
COLI_MODEL=~/Models/qwen36_i4_gs64 ./c/coli chat
```

`coli` reads the model's `config.json` and matches its `model_type` against the
family registry (`qwen3_5_moe` / `qwen3_5_moe_text` — an exact match, so other
Qwen architectures are not claimed by this engine), picks it, and drives it over the serve protocol — `coli web` and
`coli serve` (OpenAI-compatible API) work the same way.

Tool calling is supported through the HTTP gateway using Qwen3.6's native
`<tool_call>` / `<tool_response>` protocol. The gateway translates between
the native format and the supported API tool representations; see the
[per-engine API matrix](api.md#tool-calling-support).

Direct invocation without the gateway:

```sh
SNAP=~/Models/qwen36_i4_gs64 TOK=~/Models/qwen36_i4_gs64/tokenizer.json \
N_NEW=200 ./c/qwen36 256 4 prompt.txt
```

## CPU prefill batching

On AVX2/FMA CPUs, dense int8 projections process two prompt rows per weight
decode.  The same kernel is used by attention, the router, DeltaNet projections,
and the CPU shared expert.  `S=1` decode keeps the original four-register GEMV,
and non-AVX2 builds retain the established per-row implementation.  The shared
expert additionally batches gate/up/down calls across prompt rows with at most
32 MiB of temporary activations; the CUDA expert tier keeps its per-token shared
work so it can continue to overlap the in-flight GPU groups.

Both optimizations are bit-exact and on by default.  For controlled A/Bs,
`QWEN_DENSE_BATCH=0` restores per-row dense-int8 GEMVs and
`QWEN_SHARED_BATCH=0` restores per-row shared-expert calls.  A positive
`QWEN_SHARED_BATCH=N` limits each shared chunk to `N` rows.

Requirements: ~30 GB RAM for comfortable expert caching and NVMe storage for
the container. The default build is CPU-only; `make -C c qwen36 CUDA=1` adds
the optional CUDA VRAM expert tier documented in
[`qwen36-cuda-tier.md`](qwen36-cuda-tier.md). The same tier builds for AMD
through ROCm with `make -C c qwen36 HIP=1 HIP_ARCH=<gfx>` (for example
`HIP_ARCH=gfx1151`, with `ROCM_HOME` and `HIPCC` pointing at the toolchain):
measured on a Ryzen AI MAX+ 395, output bit-identical to the CPU path and 2.4x
faster than CPU-only (#1502). On Apple Silicon, `make -C c qwen36 METAL=1`
runs the forward pass on the GPU, by default in that build; see
[`qwen36-metal.md`](qwen36-metal.md).

## Vulkan

In a `VK=1` build (`make -C c qwen36 VK=1`), `COLI_VULKAN=1` puts the dense trunk on
the Vulkan device and the routed experts on the shared Vulkan expert tier
(`c/vk_tier.c`, [vulkan.md](vulkan.md#the-routed-expert-tier-vk_tierc)): a cache of
experts in device memory, filled at startup from the expert history and adapted
while you chat, computed by the device while the CPU computes the rest of the
layer step, every expert's output joining its row in rank order. It takes every
container this engine reads: the shared kernel's planar int4-g64 slots, the int8
copy of an int4 container (packed back to int4 on the device), int8 per row or gs64,
and the mixed int4 gate/up + int8 down layout. On an integrated GPU (or Lavapipe) the
trunk stays on the CPU by default while the tier is on, where it costs more on the
device than the tier gains; a discrete GPU takes both. `COLI_VK_DENSE=0` keeps the
trunk on the CPU anywhere and `COLI_VK_DENSE=1` puts it on the device anywhere;
`COLI_VK_TIER=0` turns the tier off (the trunk then goes to the device).

This engine kept no expert history before; with the tier on it keeps route_trace.h's
`.coli_usage` beside the container (`COLI_USAGE` moves it), saved at the end of
every run and serve turn, and fills the tier from it at the next start. `coli
setup` gives Qwen3.6-35B-A3B a starting one ([vulkan.md](vulkan.md#the-routed-expert-tier-vk_tierc)). With
`COLI_CUDA=1` as well, the CUDA tier wins.

On an integrated Radeon 780M, with the int4 gs64 container at cap 64 and the trunk
on the CPU, the tier decoded at 8.03 tok/s against the CPU's 6.02 and reached the
first token of a 512-token prompt in 12.3 s against 35.7 s, the same text; the
measurements and what they leave out are in
[vulkan.md](vulkan.md#measured-on-a-radeon-780m). With the dense chain on as well
(the default for this engine on an integrated GPU with the tier), decode reached
9.94 tok/s against the CPU's 6.01 and the 512-token prompt 9.5 s
([vulkan.md](vulkan.md#the-chain-on-a-radeon-780m)).

## The prefix store

An agent starts every task as a new conversation on the same system prompt and tools, thousands
of tokens, then a question of its own. Three of every four layers here are DeltaNet, whose
recurrence cannot be wound back: the state a slot holds is the last conversation's end, not the
point where the new one parts from it, so the new conversation read its whole prompt again. The
store (`prefix_store.h`, `COLI_PREFIX_STORE`, on) keeps every prompt read by content:

- the full attention layers' K/V rows in blocks of 256 tokens, each named by its tokens and the
  block before it, so every prompt that starts with the same tokens shares them;
- checkpoints of the rest (the DeltaNet recurrences and conv windows, a sliding layer's ring and
  its positions) where a prompt's messages start (the prompt is read in pieces there: after the
  system prompt, where a new conversation on it parts, and where the last message starts) and
  where a turn ends.

A request takes the deepest checkpoint its prompt starts with, when it reaches further than what
its slot holds: the rows go back into the slot's cache, the state into the layers, and only what
follows is read. Any slot takes any prefix, so a conversation the gateway sends back to the other
slot reads only what is new. The budget is a quarter of the free RAM at the first request, at most
4 GiB (`COLI_PREFIX_STORE_MB`); the least recently used entries nothing follows go first, and an
entry that would leave less than 1.5 GiB free goes only when older ones make the room. Off with the
MTP head (its rows live on its device), for a picture's prompt and for a read-out.

A request from the store gets the logits a fresh read gives: on Qwen3.6-35B-A3B the 12 steps
after a 9,757-token prompt, every step's top five logits to six decimals, the same on the CUDA
chain and on the Vulkan chain as with the prompt read whole (`tests/test_qwen36_prefix_store.py`
holds the tiny fixture to it on the CPU, and fails when the state or the rows are not put back).

Measured with a 9.7K-token system prompt (time to the first token; A1 and A2 one conversation,
B1 and C1 new ones on the same system prompt, A3 the first one again):

| | A1 | A2 | B1 | A3 | C1 |
|---|---|---|---|---|---|
| CUDA chain, RTX PRO 4000, one slot, before | 2.88 s | 0.08 | 2.88 | 0.05 | 2.83 |
| CUDA chain, one slot, the store | 3.03 | 0.10 | 0.15 | 0.16 | 0.15 |
| CUDA chain, two slots, before | 2.92 | 0.09 | 2.83 | 2.88 | 2.90 |
| CUDA chain, two slots, the store | 3.04 | 0.08 | 0.14 | 0.15 | 0.18 |
| Vulkan chain, one slot, before | 4.30 | 0.09 | 4.17 | 0.05 | 4.18 |
| Vulkan chain, one slot, the store | 4.43 | 0.10 | 0.24 | 0.26 | 0.25 |
| the CPU alone, 16 Zen 4 cores, 4.9K-token system prompt, before | 44.0 | 0.35 | 34.4 | 0.02 | 34.3 |
| the CPU alone, the store | 42.7 | 0.39 | 0.38 | 0.31 | 0.31 |

The first conversation pays its prompt read in two pieces and the checkpoint's copy (380 MiB of
rows, the DeltaNet state): 0.1 s on the CUDA chain. A3 on one slot came back from the parked
conversation before (0.05 s) and comes from the store now (0.16 s: the rows go up to the device
again). With two slots A3 was read whole before: the gateway had sent it to the slot B held.

The rows stay in the KV cache's float16. What block formats (8-bit and 4-bit, with scales every 16
or 32 values) would cost this model's rows is measured in
[experiments/kv-formats-2026-11-10.md](experiments/kv-formats-2026-11-10.md).

## Prompt-lookup drafts (on by default, `COLI_LOOKUP=0` turns them off)

When the recent tokens repeat an n-gram of the prompt or the output (a code edit, a
quote, repeated structure), the engine drafts the up to 5 tokens that followed it
and checks them in one verify forward. The DeltaNet state is copied after each verify
row, so a rejected draft rolls back by swapping a copy in. A gate drafts only where the
measured acceptance and verify cost say it pays. The output is that of plain decoding,
greedy or sampled, on the CPU, in the Vulkan dense chain and in the CUDA chain with every
routed expert on the device. Lookup stays off under a CUDA tier holding part of the
experts, `CACHE_ROUTE` and a qpack container, whose results depend on what is resident, and under the Metal graph ([qwen36-metal.md](qwen36-metal.md#speculative-decoding)), which drafts with the checkpoint's MTP head instead. On a code edit, Qwen3.6-35B-A3B decoded 7.90 tok/s with lookup against 7.42 without (1.56 tokens per forward); on a chat prompt the gate declined every proposal and the speed was unchanged. How it works, the gate, the settings and the tests:
[speculative.md](speculative.md).

## The MTP head (`Q36_MTP`)

`tools/convert_qwen36.py` carries the release's `mtp.*` tensors into
`model-mtp.safetensors`. Dense weights and norms stay f16; routed experts use
exactly the trunk's merged int8/int4, group-scale or mixed-down format.
`Q36_MTP=1` loads this block from `SNAP` on the CPU, Vulkan and CUDA paths;
unset or `0` leaves it unread there. The Metal graph reads it by default for
its own head (`QWEN36_MTP=0` turns that off; see
[qwen36-metal.md](qwen36-metal.md#speculative-decoding)). A container without
the block still decodes normally and reports that the head is unavailable. No
separate model download is needed.

For a full conversion, use the usual command. To add the head to an existing
container, only the source shards named for `mtp.*` in the release's index are
needed. This command creates a new directory, links the base files, and writes
only the head and updated metadata. The base is never modified; the destination
must be new or empty, and the expert quantization is inherited from the base.

```sh
python3 c/tools/convert_qwen36.py --model /path/to/hf-checkpoint \
  --mtp-only --base-container /path/to/converted-int4 \
  --out /path/to/converted-with-mtp
SNAP=/path/to/converted-with-mtp Q36_MTP=1 ./c/qwen36 8 4 "Explain speculative decoding."
```

**A dense model's GGUF (Qwen3.8-27B).** llama.cpp writes the head as one more
layer, `blk.<n_layers>` with `nextn_predict_layers` 1: the decoder layer's
tensors under their usual names and `nextn.eh_proj`, `nextn.enorm`,
`nextn.hnorm` and `nextn.shared_head_norm` for `mtp.fc` and the three head
norms (each stored as 1 + w, as the trunk's are). `Q36_MTP=1` reads it from the
file the container links; its MLP is the layer's dense gate, up and down with no
router and no gate. On the CUDA chain it runs on the card, its matrices placed
as the trunk's. unsloth's UD-Q3_K_XL and UD-Q4_K_XL files carry the head; their
UD-IQ2_XXS does not. Their Dynamic v3.1 files ship the head apart too, in
`MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (the same architecture, `block_count` one more,
the layer's tensors only): `tools/gguf_import.py` links the `mtp-*.gguf` it finds
beside the model (its folder, the parent, an `MTP/` folder in either; `--mtp`
names one) when its architecture, its dimensions and its layer match, and the
engine reads the head's tensors from that file and the rest from the model's.
Measured on the 27B, greedy, thinking off, every text identical to plain decoding:

| | code | prose |
|---|---|---|
| CPU (Ryzen 7 8700GE, UD-Q3_K_XL): plain / one draft / three | 3.27 / 4.99 / 6.02 tok/s | 3.40 / 4.88 / 5.10 tok/s |
| one draft, drafts accepted | 97.5 % | 80.7 % |
| RTX PRO 4000 SFF (UD-Q4_K_XL, whole card): plain / two drafts / three | 20.7 / 43.4 / 45.0 tok/s | 20.6 / 30.9 / 30.0 tok/s |
| RTX PRO 4000 SFF, v3.1 UD-Q4_K_XL (head inside): plain / three drafts | 20.3 / 47.1 tok/s | 20.3 / 31.1 tok/s |
| RTX PRO 4000 SFF, v3.1 UD-IQ2_XXS with `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`: plain / three drafts | 30.5 / 55.8 tok/s | 30.2 / 41.2 tok/s |

**DFlash2.** `COLI_DFLASH=<dir>` drafts with a DFlash2 drafter (`z-lab/Qwen3.8-27B-DFlash2`)
in the head's place on the CUDA chain: a block of 7 drafts in one pass, its context the
chain's own rows. On the v3.1 UD-Q4_K_XL file code went from 48.8 tok/s (MTP, 3 drafts) to
61.1; see [speculative.md](speculative.md#dflash2).

**A verify's rows on the tensor cores.** On the CUDA chain (sm_80 on) a verify of 4 to 8
rows, and several conversations' decode rows, go to the tensor cores' integer steps
(`bd_mmg_k`, `COLI_CUDA_BD_MMQ`) with each row the bits the GEMV gives it alone, so the
texts do not change. The 27B on the RTX PRO 4000 SFF (UD-Q4_K_XL, greedy, thinking off,
tok/s; the MTP and the two-conversation runs alternated with the GEMV alone,
`COLI_CUDA_BD_MMQ=0`):

| | GEMV alone | default |
|---|---|---|
| three MTP drafts (whole vocabulary): code / prose / list | 40.5 / 33.4 / 35.7 | 42.8 / 33.4 / 35.9 |
| `--kv-slots 8`, 2 / 8 conversations at once, together | 36.4 / 60.4 | 36.3 / 86.5 |

The grid types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S) and Q2_K and Q3_K take the same
steps: each step's weights decoded from the grids (in shared memory) and signs as the GEMV
decodes them, IQ1_S's and Q3_K's offsets folded into the weights (8 times the grid plus the
delta's sign, the code less 4) so the integer dots are the GEMV's, and the GEMV's float update
written out (`bdi_upd_*`) on both. unsloth's v3.1 UD-IQ2_XXS mixes all of them (its lm_head
Q3_K). A verify of 4 rows went from 1.75 to 1.61 decode steps, of 8 from about 2.9 to 2.0;
code / prose / list, tok/s, every text plain decoding's:

| UD-IQ2_XXS v3.1 | GEMV | tensor cores |
|---|---|---|
| MTP, 3 drafts | 56.8 / 41.2 / 45.4 | 60.7 / 40.6 / 46.5 |
| DFlash2 (`COLI_DFLASH`) | 54.4 / 36.8 / 38.7 | 65.2 / 38.9 / 40.7 |

A warp's super-block then took its x side in vector loads before the steps, the steps no
branch, the decode offsets known when it compiles, Q4_K's and Q5_K's scales a table instead of
shuffles, and IQ2_XXS and IQ3_XXS a k order where a thread holds a whole grid entry: at 8 rows
Q4_K 5120 x 17408 177 -> 147 us (the GEMV's one row 128), Q6_K 17408 x 5120 282 -> 226 (217),
IQ2_XXS 144 -> 117 (71), the same bits. The first row count it takes was measured again by
type and shape (`COLI_CUDA_BD_MMQ` in [ENVIRONMENT.md](ENVIRONMENT.md)); Q3_K takes it from one
row. Alternated with the kernel before, code / prose / list, tok/s, every text plain decoding's:

| v3.1 | MTP, 3 drafts | DFlash2 |
|---|---|---|
| UD-Q4_K_XL | 47.9 / 31.0 / 34.9 -> 50.9 / 31.6 / 35.4 | 62.2 / 32.6 / 35.6 -> 67.8 / 34.4 / 37.5 |
| UD-IQ2_XXS | 59.7 / 40.8 / 45.3 -> 63.8 / 41.7 / 46.3 | 64.7 / 38.1 / 40.2 -> 73.0 / 40.8 / 42.5 |

**Several conversations drafting (`--kv-slots` with `Q36_MTP=1`).** On the CUDA chain each
conversation keeps an MTP head state of its own (its KV cache on the card, swapped as the
trunk's), and a step's rows verify the greedy conversations' drafts as one conversation's
verify does: each draft row's DeltaNet state is copied for its rollback, a rejected draft's
conversation goes back to the state after its last standing row, and the head reads the rows
that stand. The drafts share a budget of rows a step (`Q36_MUX_ROWS`, 8): 8 rows cost 1.2 to
1.4 decode steps on the tensor cores and 32 rows 4 to 5 on this card, so more conversations
leave fewer drafts, and eight leave none. Code prompts, 256 tokens, each request on its own
slot, tok/s together; every conversation's text is the same as without drafts:

| conversations at once | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| no drafts | 20.6 | 37.3 | 57.0 | 89.1 |
| drafts within 8 rows | 48.6 | 70.3 | 80.8 | 88.2 |

The computation follows Qwen's MTP module: at position p, concatenate the
normalized embedding of token p+1 with the normalized backbone output h_p,
then `mtp.fc`, one gated full-attention decoder layer with its own KV cache,
MoE (top-8 of 256 experts and a gated shared expert), `mtp.norm`, and the shared
`lm_head`. **h_p is the backbone's output after its final norm**, normalized once more by
`mtp.pre_fc_norm_hidden`; a deeper draft takes the head's own output after `mtp.norm`.
On the released 35B checkpoint this wiring drafts better than the residual before
the norm: first drafts accepted 89.2 / 88.6 / 85.7 % against 85.1 / 88.6 / 84.0 % on a
German, an English and a code prompt. `tools/qwen36_mtp_ref.py` computes it with Qwen's
Transformers decoder layer from the exact converted weights, and the harness checks
the engine is not the other wiring.

Every backbone forward feeds the completed token/hidden pairs into the head's
KV cache; only draft rows need its full decoder computation. Rejected verify
rows are rewound, and pins preserve the pending residual. The same verify
path as prompt lookup commits tokens: output and final logits equal ordinary
decoding, including sampled `serve` turns. As for lookup, speculation is off
under a CUDA tier holding part of the experts, `CACHE_ROUTE` and qpack. The
Metal graph does not load this head: it drafts with its own, on the GPU, from
the same tensors ([qwen36-metal.md](qwen36-metal.md#speculative-decoding)).

`Q36_MTP_DRAFTS=1` is the default; `1` through `7` set the maximum depth, and
`auto` lets the measured gate choose. `Q36_MTP_PMIN` (default `0`) stops adding
deeper drafts when the newest draft's probability is below the threshold.
`Q36_MTP_VOCAB_IDS` names a whitespace-separated list of token IDs: the head
scores only those rows of the shared output matrix, with duplicates removed.
The probability is then conditional on this vocabulary. Verification still
uses the model's full vocabulary. Scores over 20 below the best are omitted
from the float probability sum.

`Q36_MTP_VOCAB=N` has the head score a list of the most used tokens instead
(`draft_vocab.h`, the list of Qwen3.8's head): the `N` tokens with the highest
counts, every token with at least 3/4 of the count of the `N`-th, and every
token of the conversation; a token the conversation uses outside the list joins
it at once. The counts come from `<model>/.coli_vocab` (`COLI_VOCAB_USAGE` names
another file), halve every 1,024 counted tokens and are written back at exit
unless `USAGE_SAVE=0`; while fewer than `N` tokens have a count, the lowest ids
fill the list. Where the head drafts on the CUDA chain the list is on by default
with `N` = 16000; elsewhere it is asked for, and `Q36_MTP_VOCAB=0` always scores
the whole vocabulary (`N` must be an integer from 0 to the vocabulary's
size). It stays off with the Vulkan chain and with `Q36_MTP_DUMP`, and
`Q36_MTP_VOCAB_IDS` takes precedence. A draft can only be a listed token, and
its probability is conditional on the list: with two or more drafts that is
what `Q36_MTP_PMIN` and `Q36_MTP_PSTEP` read. A qwen36 engine stopped by a
signal does not write the counts, nor one whose head turned off during the run
(`[mtp] ... it stays off`); `coli serve` closes its input first, so it does.

With the Vulkan chain the head runs on the device: its layer, its routing and its
routed experts through the chain's device MoE, one frame a draft. `Q36_MTP_GPU=0`
keeps the head on the CPU, and so does `Q36_MTP_DMOE=0` or a device without the
chain's MoE. With the CUDA chain and every routed expert on the card the head runs on
its device the same way (`qwen36_mtp_cuda.h`: the chain's ops, the head's experts
uploaded once as the tier's int8 or int4-g64 and read from an expert table of their
addresses). There a head that cannot go on the device stays off: beside the card the
CPU's head cost 5.1 ms a draft row and decode fell from 98 to 85-88 tok/s. Under a
CUDA tier holding part of the experts there are no speculative steps, and `Q36_MTP=1`
leaves the head off and says so. On the CUDA chain the head also picks its draft and the
draft's probability on the device (`cc_pick`): 8 bytes come down a draft, not the
vocabulary's logits. `Q36_MTP_VOCAB_IDS` and `Q36_MTP_DUMP` keep the scores coming down.
With the `Q36_MTP_VOCAB` list the head reads only the listed rows of the `lm_head`
already on the card (`cc_matmul_rows`), not the whole matrix; the card keeps a copy
of the list, sent whole after a rebuild and by its new ids after an append. A
backend without `matmul_rows` scores the whole vocabulary.

Measured on an RTX PRO 4000 before the `Q36_MTP_VOCAB` list, the head scoring the
whole vocabulary (Qwen3.6-35B-A3B int4-g64, `coli serve`, answers of 128 tokens, two
alternated rounds of three):

| `Q36_MTP_DRAFTS` | Vulkan chain | CUDA chain | drafts accepted |
|---|---|---|---|
| no head | 84.2-86.0 tok/s | 97.9-98.2 tok/s | |
| 1 (the default) | 93.9-97.4 tok/s | 106.8-108.5 tok/s | 84-87% |
| 2 | 82.0-83.7 tok/s | 90.6-91.3 tok/s | 62% |
| 3 | 67.6-70.7 tok/s | | 42% (a 300-token answer) |

A verify of more rows reads more routed experts: from the runs' forward counts, a
verify of two rows costs about 1.5 decode steps and one of three about 2. With a
draft row at 1.5 to 1.7 ms, one draft is the depth that pays. The greedy story of 232
words is the same text on both chains, with and without the head. On that machine's CPU alone
(Core i5-13500, answers of 96 tokens) one draft takes decode from 13.7-13.9 to
14.7-14.9 tok/s, 74% of the drafts accepted. Greedy answers with and without the head are byte-identical.
`tests/vulkan_engines.sh qwen-spec` runs the harness below in the chain on Lavapipe.

Historical measurements from the earlier MTP prototype, Radeon 8060S (Strix
Halo, RADV), Qwen3.6-35B-A3B int4-g64, 24 GB tier, chain on, 256-token answer:

| trunk | without head | with head | acceptance |
|---|---|---|---|
| int8 | 37.6 tok/s | 44.4 tok/s | 90.6% |
| int4 | 45.6 tok/s | 52.0 tok/s | 89.0% |

A separate depth comparison measured 65.3 / 63.0 / 63.0 tok/s and 1.78 / 2.07 /
2.48 tokens per forward at depths 1 / 2 / 3. These are retained as historical
context, **not measurements of this checkpoint port**: weights and hidden-state
wiring changed, so acceptance and speed must be remeasured.

`make -C c qwen36-tiny-mtp-check` generates a fixture with fused experts and a
random head under the release names. On int8 and int4-g64 containers it checks
draft logits against the independent reference (absolute tolerance `1e-6`),
every depth through seven with natural/forced proposals, byte-identical output
and final logits, vocabulary/probability controls, and multiple `serve` turns
including prefix reuse and pin restore. `Q36_MTP_FORCE=reject|accept|mixed|cycle|row1..row7`
and `Q36_MTP_DUMP=<file>` are test controls, following the Qwen3.8 harness.

## The expert kernel

Routed experts run through `c/expert_ffn.h`, a header shared with the other
MoE engines rather than a set of GEMVs of this engine's own. Three things
changed with it, measured on the real gs64 container at full residency on an
8-core AVX-512 box (61 GB, DDR5-5600, 58 GB/s DRAM read):

- **The int4 stays int4.** The engine used to unpack every expert to int8 at
  load; the kernel keeps the container's nibbles, repacked once into a planar
  layout where `and 0x0F` yields 32 elements in order and `srli 4` the other
  32, so a block costs no unpack instruction. Half the bytes per token and half
  the expert-cache RSS: peak RSS at cap 256 went from 25 GB to 15 GB.
- **A layer is a unit of work.** gate+up share one pass over the activation,
  and threads split (expert, row-chunk) items: two OpenMP regions per layer
  instead of 3 x top-k. A prompt row routed to an expert another row already
  used reads that expert from cache, not DRAM.
- **Same tokens.** Activations stay f32 (the kernel also has an int8
  activation mode, `mode 1`, not wired in here: same policy as `IDOT`). The
  only difference from the old path is the accumulation order inside a dot;
  a 1024-token greedy decode on the real container is byte-identical, and CI
  pins old vs new on a tiny int4 fixture at caps 1, 2, 8 and 16.

Over a 1024-token greedy decode at cap 256 (same prompt, byte-identical
text): 12.8 -> 15.7 tok/s, MoE per token 34 -> 20 ms on average and 30 -> 17
ms in the last windows, peak RSS 29 -> 17 GB. Of the 20 ms, 11 are the kernel
(the DRAM floor for the int4 bytes is 9) and 6 are the residual misses of a
97.6% hit rate, fetched one at a time; that fetch is the next thing to
overlap, not this kernel. (Since then a step that lacks two experts or more
reads them side by side, a thread an expert: `c/expert_jobs.h`,
`Q36_EXPERT_JOBS`.) `tests/test_expert_ffn` holds the numerics.
`QWEN_EXPERT_KERNEL=0` restores the int8 path for A/Bs. The CUDA expert tier
uses this kernel too for the experts it leaves to the CPU, and converts the
planar bytes to its own pair layout when it uploads one (#2090).

## The dense trunk: integer dot products

Every dense GEMV of a token, the DeltaNet in and out projections, the
attention q/k/v/o, the shared expert and lm_head, used to multiply int8
weights by f32 activations: each weight byte converted to f32 and fed to an
FMA, eight weights per instruction. On a 16-core AVX-512 host lm_head
(248320 x 2048 int8, 508 MB) ran at 29 GB/s on a memory bus that does 80:
the kernel was the limit, and the dense part of the token is 1.9 GB of int8
on the 35B, three times what the routed experts read.

Since 1.12.1 the activation is quantized to int8 once per call (one scale,
amax/127, the same contract the expert integer kernels use) and the products
are integer: 16 weights per instruction on SSSE3 (maddubs + madd pairs), 32 on AVX2, 64 on AVX-512 VNNI, exact
int32 sums scaled once per output. The routed experts take the same path for
their activations. Measured on Qwen3.6-35B-A3B, 8 threads, 300 decoded
tokens, every expert resident, perplexity on 4 x 512 tokens of English text:

| | tok/s | ms/token: DeltaNet proj / out, attention, lm_head, expert compute | perplexity |
|---|---|---|---|
| f32 activations (1.12.0) | 6.71 | 21.9 / 8.6, 9.5, 12.6, 22.7 | 13.79 |
| int8 activations, dense trunk (`COLI_DENSE_IDOT=1`) | 7.35 | 17.4 / 6.3, 7.7, 10.2, 22.7 | 13.92 (+1.0%) |
| int8 activations, routed experts (`QWEN_EXPERT_ACT=i8`) | 7.20 | 21.9 / 8.6, 9.5, 12.6, 15.9 | 13.80 (+0.1%) |
| both (the 1.12.1 default) | **8.23** (+22.6%) | 17.2 / 6.3, 7.5, 10.1, 15.6 | 13.97 (+1.3%) |

Both are the default; `COLI_DENSE_IDOT=0` and `QWEN_EXPERT_ACT=f32`
restore the f32 kernels, which stay bit-identical to their references.

**int4 for the trunk is opt-in, per component.** `COLI_DENSE_BITS=4` stores
the dense matrices as int4 in blocks of 64 with one scale per block (the
planar layout of the grouped expert kernel) and halves the bytes the token
reads, but the parts of the trunk pay 4 bits very differently, so
`COLI_DENSE_INT4` picks which ones take it:

| int4 on | tok/s | perplexity |
|---|---|---|
| nothing (int8) | 7.35 | 13.92 |
| `lmhead` | 8.15 (lm_head 10.1 to 8.4 ms; the total is within noise of the cache warming) | 14.13 (+2.4% vs f32) |
| `lmhead,dnproj,dnout` | | 14.56 (+5.6%) |
| `lmhead,dnproj,dnout,shexp` | | 14.94 (+8.3%) |
| everything (`attn` included) | 8.09 | 15.17 (+10%) |

A least-squares refinement of the block scale was tried and changes nothing
(15.16 against 15.17): the loss is the matrices' sensitivity, not the
quantizer. If you take one, take `lmhead`: 254 MB less per token for the
smallest cost.

## `canonical.qc`: the dense trunk converted once

At every start the engine reads the dense matrices (16-bit floats in the
container) and quantizes them to int8 (`qw_quantize`): 1.9 GB of int8 on the
35B, made from 3.9 GB of f16 through f32 copies. `qwen36-canonical` does that
conversion once and writes the result beside the model (1.94 GB of disk for the
35B). The tool is not in the release archives; build it from the source:

```sh
make -C c qwen36-canonical
./c/qwen36-canonical /path/to/model        # writes /path/to/model/canonical.qc
```

When `canonical.qc` is there (or `QWEN_DENSE_CACHE` names it), the engine reads
the matrices from it instead of converting them: the same bytes, so the same
logits, without the conversion and its f32 copies at start. They are copied into
ordinary memory, as after a conversion, and the file is closed once they are: the
CPU reads every dense matrix at every token. On an 8 GB M1 the 35B model is then
ready in 3.6 s instead of 4.4, with a peak memory footprint of 3.5 GB instead of
4.7 and the same speed ([experiment manifest](experiments/qwen36-canonical-dense-2026-10-07/manifest.json)).
The Metal graph ([qwen36-metal.md](qwen36-metal.md)) does not copy them: it reads
the matrices in place and keeps the file mapped.

The file is checked against the model before it is used: the list of matrices
and their shapes, the quantizer (`QDF_QUANTIZER`), and the first and last 128
bytes of every source matrix. So a file made from other weights (a full fine-tune
of the same shape too) or for another quantizer is not used. The check samples
the source and is not a checksum: an edit confined to the middle of a matrix is
not seen, and the int8 rows of the file are not verified. A file beside the
model that does not match (other weights, a converter that changed with an
engine update, a damaged file) is set aside with the reason, and the matrices
are converted at start as without it; run `qwen36-canonical` again then. A file
named by `QWEN_DENSE_CACHE` that does not match stops the start with the reason.

It is used only where every dense matrix is the int8 copy the engine would make:
the whole model, `COLI_DENSE_BITS=8` (the default), no `COLI_KEEP_F32`, and a run
on the CPU, not with `COLI_CUDA=1` or `COLI_VULKAN=1`, and not in the Segment and
Edge adapters. `COLI_CUDA_DENSE_CACHE=1` lets a `COLI_CUDA=1` run use it too (the
placer uploads the int8 rows and scales, which are the file's or the conversion's);
`QWEN_DENSE_CACHE_VERIFY=1` is a start that converts every matrix anyway and
compares it with the file, byte for byte. A `VK=1` build that runs on the CPU, as the Linux and Windows
release binaries do without `COLI_VULKAN=1`, uses it. The tool converts BF16, F16
and F32 dense matrices, with or without the `language_model.` prefix (the
containers of `convert_qwen36.py`); it does not convert a qpack container's
affine matrices. Delete the file to go back to the conversion at start.

## Cache-aware routing (`CACHE_ROUTE`, off by default)

The residual misses above are the lever's target. `CACHE_ROUTE=1` ports the
GLM engine's max-rank re-routing ([CACHE_ROUTE.md](CACHE_ROUTE.md),
arXiv:2412.00099) to this engine with two residency levels: inside the top-`M`
window, a slot past the sacred top-`J` prefers an expert already in the VRAM
tier, then one in the RAM cache, then the plain ranking. It is **lossy**: it
changes which experts run, so the semantic contract is off while it is set and
the footer prints what it cost, `route_agree` (overlap with the true top-K)
and `route_kl` (mass KL), next to the swap and hit rates. Unset, the router
is the original loop and the token ids are byte-identical; `ROUTE_AGREE=1`
alone prints the meters at 100 % / 0 without touching routing.

Qwen3.6 routes top-8 (plus the shared expert), so the default `ROUTE_J=2`
leaves six substitutable slots per token; the tiny fixture routes top-2 and
needs `ROUTE_J<2` to show any swap at all. A/B it the way the GLM doc does:
same prompt and seed, tok/s and hit rate against agreement and KL, and treat
`PPL=1` on a teacher-forced reference as the quality bar.

## Teacher forcing (`TF=1`)

The greedy oracle (`SNAP=... ./qwen36 8 8 ref.json`) compares the tokens the
engine generates after the prompt. `TF=1` on the same reference compares every
position instead: the reference's `full_ids` go through the model as a prompt,
256 rows at a time, every row's logits are read out, and the argmax at position
`s` is checked against `tf_pred[s]`, the torch model's argmax over one forward
of the whole sequence (`tools/make_qwen36_tiny.py --emit-ref` and
`tools/make_qwen36_oracle.py` write it). The prompt's own positions are in the
comparison, which the greedy run never looks at: this is the prefill path
checked apart from the decode. A mismatch is named on stderr and exits 1,
`ORACLE_TF_MAX_MISMATCHES=<n>` allows that many, `DEBUG_LOGITS=1` prints a
mismatched position's top five logits and its top1-top2 gap (a near tie shows
as the small gap it is), and `DUMP=<file>` takes one row a position. The CI
gate on the generated fixture is `make -C c qwen36-tf-check`:

    COLI_DENSE_I8=0 SNAP=qwen36_tiny_v128_c TF=1 ./qwen36 8 8 qwen36_tiny_v128/ref_full.json
    TEACHER-FORCING: 21/21 positions match the reference | 338.0 pos/s

## Which container?

The gs64 container carries one scale per 64-weight group instead of one per
row. Against the per-row container it measured a cosine to the int8 anchor of
0.99313 instead of 0.98777 and a KL of 0.080 instead of 0.109, about 44% less
quantization error. On GLM, per-row int4 was the root cause of think-mode loops and
never-terminating generations (#455), and group scales fixed them in
controlled A/Bs — with `moe_intermediate_size=512`, Qwen's rows are short, so
per-row quantization error concentrates the same way. The gs64 container costs
~1.7 GB more on disk and a few percent on cold-start; warm decode speed is the
same or slightly better.

**Mixed: int8 `down`, int4 gate/up.** `convert_qwen36.py --ebits 4 --gs 64
--down-bits 8` (`--down-gs` for grouped down scales, 0 = per row) writes one
slab per expert with `down_proj` in int8 and gate/up as above -- 5.7 bits per
weight against gs64's 4.5. It is the knob that produced the #1370 numbers on
wikitext-2 (16 x 512 tokens): gs64 7.325, mixed 7.281, all experts int8 7.153,
Ollama's Q4_K_M 7.147 -- `down` alone recovers a quarter of the gap to int8,
the rest sits in gate/up, and at equal bits Q4_K_M's asymmetric quantizer is
ahead. Keep it as a measurement tool and a middle step for boxes with RAM to
spare; it is not the answer to the gap. The engine tells the layout apart by
size and reads each matrix in its own format on the CPU path; the CUDA VRAM
tier takes one format per expert, so the routed experts of a mixed container
stay on the CPU, said with a line under `COLI_CUDA=1`; the dense trunk still
goes to the card (#2090).

## Which checkpoints, and what the banner calls them

These Qwen checkpoints resolve to this engine: two hybrid MoE ones that declare
`model_type: qwen3_5_moe_text`, a dense one that declares `qwen3_5`, and the
all-attention Qwen3 MoE (`qwen3_moe`) of Qwen3-Coder:

| checkpoint | layers | experts | hidden | banner |
|---|---|---|---|---|
| Qwen/Qwen3.6-35B-A3B | 40 (10 attention) | 256, top-8 | 2048 | `Qwen3.6-35B-A3B · 35B MoE` |
| Qwen/Qwen3.8-2.4T-A95B | 92 (23 attention) | 512, top-10 | 8192 | `Qwen3.8-2.4T-A95B · 2.4T MoE` |
| Qwen/Qwen3.8-27B | 64 (16 attention) | none: one MLP of 17408 per layer | 5120 | `Qwen3.8-27B · 27B` |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | 48 (all attention) | 128, top-8 | 2048 | `Qwen3-Coder-30B-A3B · 30B MoE` |
| cerebras/Qwen3-Coder-REAP-25B-A3B | 48 (all attention) | 103, top-8 | 2048 | `Qwen3-Coder-REAP-25B-A3B · 25B MoE` (named, not run here) |

The registry names a checkpoint by its geometry (`display_variants` on the
`qwen36` descriptor), so the banner says what is on disk. A config that
matches neither, a tiny fixture for instance, is named by its own
`model_type` and measured geometry rather than by a sibling's parameter
count (#1045).

The 2.4T checkpoint is **architecture-identical** to the 35B: same layer
pattern, every engine guard holds, and the registry's planner puts its KV
cache at 1.44 GiB for 8k context and 46 GiB at the 256k maximum, with a
context-free DeltaNet state of 0.55 GiB. What this engine cannot do for it
is hold the experts: the warmstart keeps every expert in RAM by design (see
`--ram` below), which is ~1.4 TB of int4 for 2.4T. Serving it needs the
disk-streaming design, not this one. The conversion and the geometry checks
are in place so that work starts from a verified shape, not from a guess.

### The dense 27B

Qwen3.8-27B (#1757) is `Qwen3_5ForConditionalGeneration`: the same Gated
DeltaNet + gated attention layers, with one SwiGLU MLP per layer and no
router. The engine loads that MLP as the shared expert, ungated, and routes
nothing; the converter writes `num_experts: 0` and the MLP width into
`qwen36_meta.json`. It ships Qwen3.8's `chat_template.jinja`, not Qwen3.6's
(the same file the qwen38 renderer is pinned to): the converter copies it
into the container, and the gateway recognises it and renders with the
Qwen3.8 rules (reasoning on by default at `xhigh`, the XML tool-call form,
history that keeps its thinking) while the engine stays qwen36. The API model
id is `qwen3.8-27b-colibri`.

```bash
python3 tools/convert_qwen36.py --model <Qwen3.8-27B download> --out q27_c
./coli chat --model q27_c --gpu none
```

The container keeps the weights in f16 (51 GB) and the engine quantizes
them while loading. Every weight is read for every token, so speed is set by
memory bandwidth, not by the disk. Measured on a 16-thread CPU server
(8 OpenMP threads), perplexity over 1000 tokens of human-written text:

| dense weights | RSS | scoring | perplexity, English | perplexity, Italian |
|---|---|---|---|---|
| int8 (default) | 29.1 GB | 2.25 tok/s | 4.85 | 11.19 |
| `COLI_DENSE_BITS=4 COLI_DENSE_INT4=shexp,lmhead` | 21.6 GB | 3.15 tok/s | 4.94 (+1.8%) | 11.69 (+4.5%) |
| `COLI_DENSE_BITS=4` (everything) | 18.8 GB | 3.72 tok/s | 5.02 (+3.5%) | 12.15 (+8.6%) |

Through the gateway (`coli serve`), greedy decode ran at 2.1 tok/s in int8 and
3.45 tok/s with everything in int4, after a load of 73 and 114 s; the answers
to the same English, Italian and Turkish questions were the same but for a word.

With the trunk in int4 the CPU interleaves its matrices by 16 rows at load
(`[qwen36] trunk: 401 int4 matrices interleaved by 16`), so one integer
dot product advances sixteen rows and a group of 64 needs no sum of its own
for every row; the answers keep their bits (`Q36_ILV16=0` keeps the
grouped layout). On a Ryzen 7 8700GE (16 threads), every matrix in int4, a
1000-token prompt and 300 tokens of decode through `coli serve`:

| build | prompt before | prompt now | decode before | decode now |
|---|---|---|---|---|
| x86-64-v3 (the release's) | 9.5 tok/s | 22.4 tok/s | 3.8 tok/s | 4.0 tok/s |
| native (AVX-512 VNNI) | 9.2 tok/s | 41.1 tok/s | 3.7 tok/s | 4.0 tok/s |

The int8 trunk's prompt on the same CPU is 43.6 tok/s, its decode 2.3.

The MLP is 17 of the 27 billion parameters, so int4 on the MLP and the LM head
keeps most of the saving at half the loss. With a matrix in int4 the engine
no longer keeps its int8 copy (`COLI_DENSE_KEEP_I8=1` does); that is what
brings the full int4 run from 42.4 to 18.8 GB.

#### From a GGUF on a CUDA card

unsloth's dynamic mixes give a DeltaNet layer's `attn_qkv` and `attn_gate` two
ggml types in about half the layers (UD-IQ2_XXS: IQ1_M or IQ1_S beside IQ2_XXS in
25 of 48; UD-Q4_K_XL: Q4_K beside Q5_K in 26). Such a layer's in_proj sits on the
card as two tensors in the file's two types (`[dnp] N of them as two tensors`), so
every layer is on the device and the CUDA chain runs the trunk. On an RTX PRO 4000
(24 GB), through `coli serve`, prompts of 1000 and 4000 tokens, then 128 tokens of
decode:

| file | before: prompt 1K / 4K, decode | now: prompt 1K / 4K, decode |
|---|---|---|
| UD-IQ2_XXS | 19.5 / 18.2, 10.0 tok/s | 408.0 / 242.6, 29.5 tok/s |
| UD-Q4_K_XL | 18.9 / 17.4, 9.6 tok/s | 580.7 / 300.0, 19.5 tok/s |

Before, a layer with two types kept its in_proj on the CPU and the chain
stayed off (`the DeltaNet in_proj of layer 1 is not on a device`).

The 27B's attention has six query heads a kv head (24 over 4). The chain's
prompt attention on the tensor cores took groupings that divide 64, so its
prompt rows went to a kernel on the CUDA cores, and its decode, which follows
the prompt's path for its bits, read every position a block a head. Both now
run as for the other models (`cc_attn_f2` three or six warps a block, a kv
head's heads a block in the decode); the same card, prompts of 1000, 4000 and
8000 tokens, the decode after 1000 and after 8000:

| file | prompt 1K / 4K / 8K | decode after 1K / 8K |
|---|---|---|
| UD-IQ2_XXS, before | 411 / 244 / 144 tok/s | 30.3 / 14.7 tok/s |
| UD-IQ2_XXS, now | 494 / 495 / 492 tok/s | 31.9 / 28.3 tok/s |
| UD-Q4_K_XL, before | 556 / 290 / 160 tok/s | 19.2 / 12.1 tok/s |
| UD-Q4_K_XL, now | 762 / 804 / 810 tok/s | 21.0 / 19.8 tok/s |

`cc_attn_f2` needs compute 7.5. On a V100 (7.0) the prompt takes `cc_attn_fk`,
two tokens in 12 of a block's 16 query rows, and the decode the same blocks as
above. Tesla V100-PCIE-32GB, UD-IQ2_XXS, a 6,000-token prompt (medians of five)
and a 15,900-token one (one run before, two now);
`COLI_CUDA_CHAIN_FLASH2=0` is the before:

| V100 | prompt 6K / 15.9K | decode after 6K / 15.9K |
|---|---|---|
| before | 181 / 94.5 tok/s | 16.6 / 9.0 tok/s |
| now | 391 / 368 tok/s | 33.1 / 31.8 tok/s |

#### The fastest defaults: the MTP head, a long context, a smaller card

unsloth's UD-Q4_K_XL carries the checkpoint's MTP head as one more layer, and its other files take the
v3.1 head beside them (`MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, linked by `coli import` or `coli setup`). With
`Q36_MTP` unset the head drafts by itself, three drafts a verify, wherever its drafts run on the device
or the decode is the CPU's (`[mtp] the checkpoint's MTP head drafts`); `Q36_MTP=0` keeps it off. Beside
the Vulkan chain the head runs on the device too, as on CUDA, when its matrices and the chain's KV cache
whole fit there; else it stays off (on the CPU it would slow a Vulkan decode).

The CUDA chain's reserve for its KV mirrors counted them as floats where they are float16: at the
default 64K context it kept 8.6 GB from the trunk where 4.3 were needed, the trunk lost 21 matrices to
the CPU on a 24 GB card, and the chain stayed off (`the shared expert's gate of layer 56 is not on a
device`).

Three short answers (a fact, a Python function, Italian prose) and a 1209-token prompt, greedy, through
`coli serve`'s engine at the default 64K context:

| UD-Q4_K_XL | before (tok/s) | now (tok/s) | prompt, now |
|---|---|---|---|
| RTX PRO 4000 (24 GB), CUDA | 8.6-9.5 | 39.4-57.5 (no drafts 17.6-24.7) | 835 tok/s (22 before) |
| the same card, Vulkan | 13.6-15.9 | 18.5-26.9 | 471 tok/s |
| Ryzen 7 PRO 8700GE, CPU | 3.3-4.0 | 5.3-7.8 | 29 tok/s |

On CUDA and the CPU the texts are those without drafts. On Vulkan a verify's rows take the chain's
batched kernels, whose sums can round a near tie the other way: here the Italian answer of the 24 GB
run matched CUDA's with drafts and not Vulkan's own without them. More drafts help code and cost the rest (five: 70.9 tok/s for the
function, 24.4 for the prompt's answer, against 57.5 and 48.3 with three); the gate's own depth
(`Q36_MTP_DRAFTS=auto`) measured slower than three on every answer.

On a smaller card the file decides. UD-Q4_K_XL (17.7 GB) does not fit 12 GB: the Vulkan chain keeps 48
of 64 layers on the device and runs the rest on the CPU (3.9-4.2 tok/s; 3.3 at 8 GB), and the CUDA chain
does not start (6 tok/s on the per-matrix path). UD-IQ2_XXS (7.2 GB) fits whole:

| UD-IQ2_XXS | decode |
|---|---|
| CUDA, 24 GB or a 10 GB budget (`--vram 10`), its MTP head | 46.4-71.9 tok/s |
| Vulkan, 8 or 12 GB (`COLI_VK_DEVICE_CAP_MB`), no head: at 64K it would not leave the KV cache room (`[mtp] the checkpoint's MTP head stays off`) | 15.8-18.6 tok/s |
| Vulkan, 16 GB, its MTP head | 18.6-25.9 tok/s |
| Ryzen 7 PRO 8700GE, CPU, its MTP head | 7.3-10.3 tok/s |

`coli setup` offers both files (`qwen38-27b`, `qwen38-27b-iq2`) and picks by the machine.

A DFlash2 drafter (`COLI_DFLASH`) whose rows the card refuses now gives its memory back: kept, it left
the chain's prompt chunks so little room that a 1209-token prompt took 67 s instead of 1.5.

#### Images

Qwen3.8-27B reads images. Its vision tower is the ViT of the whole family
(27 blocks, hidden 1152, patch 16, 2x2 merge; only the output width follows
the text model), so the engine runs it through the same `qwen38_vision.h`
the qwen38 engine uses, now split across OpenMP threads. The converter copies
it into `model-vision.safetensors` and writes its shape into
`qwen36_meta.json`, together with `preprocessor_config.json`.

What is specific to this family is where the image sits in the rope. The
attention layers use interleaved M-RoPE (`mrope_section` [11, 11, 10]): an
image token at merged (row, col) is rotated by (start, start + row,
start + col), the text after the image resumes at start + max(rows, cols),
and every later position carries that offset (HF's `rope_deltas`). The
engine follows `Qwen3_5Model.get_rope_index` exactly; with plain 1D
positions the tiny oracle below loses 10 of 16 tokens.

An image reaches it the way it reaches the other vision engines: a path in
a `coli chat` message, an attachment in `coli web`, or an `image_url` part
on `/v1/chat/completions`. One image per request. `Q36_MAX_IMAGE_TOKENS`
caps the tokens an image costs, 2048 unless set (the preprocessor's own ceiling
is 16384); the image is shrunk, not cropped.

`tools/make_qwen36_vl_tiny.py` builds a toy `Qwen3_5ForConditionalGeneration`
and a reference from transformers with one 4 x 8-patch image; the engine
matches it token for token, and `tests/test_qwen36_vision_serve.py` holds the
IMAGE frame path to the same tokens. Qwen3.6-35B carries the same tower, so a
35B container converted with this converter gets images too; only the 27B has
been run with real pictures.

Not yet: the CUDA tier (a dense checkpoint runs on the CPU), the MTP head
(skipped by the converter), video, and an int4 container on disk.

### Qwen3-Coder-30B-A3B

Qwen/Qwen3-Coder-30B-A3B-Instruct (Apache-2.0) is `Qwen3MoeForCausalLM`: 48
attention layers and no DeltaNet, no attention output gate, no shared expert,
rotary over the whole head (`rope_theta` 1e7), plain RMSNorm weights, and 128
experts top-8 renormalized (`norm_topk_prob`). The converter recognises
`model_type: qwen3_moe` and writes exactly that into `qwen36_meta.json`
(all-attention `layer_types`, `shared_inter: 0`, `partial_rotary_factor: 1.0`,
`zero_centered_norms: false`); the engine then skips the shared expert and
passes the attention output ungated. The REAP prunes are the same
architecture with fewer experts and resolve to the same family under their
own name. The chat template is its own: tools as XML, calls as
`<tool_call><function=...><parameter=...>`, and no thinking at all. The gateway
recognises it from the template, renders it byte for byte
(`tests/test_qwen3_coder_chat_template.py` holds it to the release's
`chat_template.jinja`), and keeps `enable_thinking` off. The API model id is
`qwen3-coder-30b-a3b-colibri`.

```bash
hf download Qwen/Qwen3-Coder-30B-A3B-Instruct --local-dir qwen3-coder     # 61.1 GB, bf16
python3 tools/convert_qwen36.py --model qwen3-coder --out qwen3-coder-i4 --ebits 4 --gs 64
coli serve --model qwen3-coder-i4 --cap 128     # every expert in RAM
coli serve --model qwen3-coder-i4 --cap 32      # 6.5 GB resident
```

The int4 gs64 container is 19 GB and converts in under a minute; `--ebits 8`
gives a 30 GB int8 one. As everywhere on this engine, `--cap` sizes the
expert cache and `--ram` does not (see below).

Against the bf16 release, on a 325-token code question and answer, teacher
forced (every position's logits; the reference reads the release one layer at
a time in f32):

| experts | dense trunk | top-1 = bf16 | top-5 overlap | mean \|Δ log p\| | max \|Δ log p\| |
|---|---|---|---|---|---|
| int4 gs64 | int8 (the default) | 96.9% | 91.1% | 0.176 | 3.74 |
| int4 gs64 | f32 (`COLI_DENSE_I8=0`) | 96.0% | 91.7% | 0.134 | 2.59 |
| int8 | int8 | 95.1% | 95.2% | 0.098 | 2.13 |
| int8 | f32 | 98.1% | 97.8% | 0.022 | 0.60 |

Decode on a Ryzen 7 PRO 8700GE (8 cores, 64 GB, NVMe RAID), the CLI from a cold
cache, 128 tokens, dense trunk int8:

| container | experts cached per layer | decode | resident |
|---|---|---|---|
| int4 gs64 | 128 (all) | 8.5 and 9.6 tok/s (two runs) | 15.2 GB |
| int8 | 128 (all) | 6.4 tok/s | 25.1 GB |
| int4 gs64 | 32 | 5.1 tok/s | 6.5 GB |
| int8 | 32 | 3.8 tok/s | 9.6 GB |

Through `coli chat` with `--cap 128` and the cache warm, a 577-token answer
streams at 13 tok/s. Prefill is the slow part on the CPU: a request whose tool
block makes the prompt about 500 tokens takes around two minutes from a cold
cache.

![Qwen3-Coder-30B-A3B in coli web](media/qwen3-coder-web.png)

#### unsloth's GGUFs (the setup's `qwen3-coder`)

`coli setup --model qwen3-coder` downloads
[`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF)'s
UD-Q4_K_XL (17.7 GB) and `qwen3-coder-q3` its UD-Q3_K_XL (13.8 GB), read in place (`arch qwen3moe`); the
int4 container above stays installable as `qwen3-coder-30b`. Served through `coli serve` with the 64K default
context, four answers of 256 tokens and a 2624-token document (its prompt tokens over the time to the first
token), machine D (RTX PRO 4000, 24 GB) and A (Ryzen 7 PRO 8700GE, 16 threads, the CPU; 128-token answers):

| file | backend | decode | prompt |
|---|---|---|---|
| UD-Q4_K_XL | CUDA | 123.9-124.8 tok/s | 2923 tok/s |
| UD-Q4_K_XL | Vulkan | 107.5-109.0 tok/s | 2378 tok/s |
| UD-Q4_K_XL | CPU (A) | 26.1-27.5 tok/s warm | 67 tok/s |
| UD-Q3_K_XL | CPU (A) | 28.9-30.4 tok/s warm | 67 tok/s |
| int4 gs64 container | CPU (A) | 23.7-24.7 tok/s warm | 75 tok/s |

On Vulkan every one of the 6144 experts stays on the card: the KV mirror is planned for the positions the card
holds beside them (58368 of the 65536), and grows past them only when a conversation gets there. Before, the
mirror took the whole context's 5.25 GiB from the expert tier at the first request, 1986 experts went to the
CPU, and the same server decoded at 27-48 tok/s with the document's prompt at 539 tok/s
([vulkan.md](vulkan.md#the-kv-mirror-beside-every-expert)).

With CUDA the tier does it: where every expert fits with less of the room it keeps for the chain's KV mirrors
(the whole context's), it gives the experts what they lack (0.21 GB here) and the chain plans its mirrors for
the positions the rest holds beside a 4096-row prompt chunk (62464), growing past them an eighth at a time by
taking experts back (`qt_mirror_room`, `q36cc_plan_cap`). Qwen3.6-35B-A3B UD-Q4_K_M at its 128K default on the
same card: 67584 positions planned, every one of its 10240 experts on the card, 105.3-109.2 tok/s and a
2670-token prompt at 4041 tok/s, against 96.1-98.3 and 335 with the whole context's room kept, the same text as
`--ctx 16384`.

### Flint

[RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint) (Apache-2.0) is
a 40B MoE with 2.5B active (`model_type: flint`): 49 attention layers, the
first two dense (one MLP of 6144), the other 47 with 256 experts top-6 (512
wide) beside an ungated shared expert (1024 wide), routed by sigmoid and
renormalised. Every attention head has a learned sink
(`self_attn.softmax_offset`: one more logit in the softmax's denominator, with
no value); 35 layers see a sliding window of 513 positions (their own
included) with RoPE, the other 14 every position without it; 32 query heads,
4 KV heads, head dim 128.

The CPU, the Vulkan chain and the CUDA chain run all of it. The tokenizer
splits digits by three and CJK runs before o200k's letter rules
(`tests/test_qwen36_tokenizer_flint.c` against HF's tokenizers). The chat
template is GLM's tool-call form with no thinking switch: the model writes
`<think>` when it decides to reason, and the gateway files what follows as
reasoning (`tests/test_flint_chat_template.py` holds the renderer to the
release's template byte for byte). A turn ends on any of the four tokens the
model declares (`<|end_of_text|>`, `<|user|>`, `<|observation|>`,
`<|developer|>`: config.json's `eos_token_id`, a GGUF's `eog_token_ids`);
after a tool call the model writes `<|observation|>`, and the tool answers
there. `tools/make_flint_tiny.py` writes a tiny
Flint with a float32 reference; CI runs it on the GGUF path (`Linux (generated
qwen36 oracles)`).

```bash
hf download RecursiveSI/flint --local-dir flint                    # 75 GB, bf16
python3 tools/convert_qwen36.py --model flint --out flint-i4 --ebits 4 --gs 64
coli import flint-UD-Q3_K_XL.gguf                                   # or any unsloth/flint-GGUF file
```

Every file unsloth published and the int4 gs64 container, on an RTX PRO 4000
(24 GB) with 62 GB of RAM: a 161-token prompt and 127 tokens, prompt / decode
in tok/s, the median of three runs after a warm-up. NLL is the teacher-forced
loss in nats per token over the first 2048 tokens of the GPL-3 text, on the
Vulkan chain: a text the model knows nearly by heart, so every bit lost
shows. (On a text it does not know, 2048 tokens of colibri's own docs and
code, every file from BF16 to UD-IQ1_M lands between 2.30 and 2.42 and the
order is lost in the noise.)

| file | size | NLL | CPU | Vulkan chain | CUDA chain |
|---|---|---|---|---|---|
| BF16 | 79.6 GB | 0.534 | 9 / 2.4 | 66 / 28.1 | 9 / 2.4 |
| Q8_0 | 42.3 GB | 0.537 | 89 / 13.9 | 81 / 54.5 | 57 / 29.8 |
| UD-Q6_K_XL | 36.3 GB | 0.541 | 86 / 15.4 | 116 / 65.7 | 104 / 51.4 |
| UD-Q5_K_XL | 29.9 GB | 0.547 | 89 / 15.4 | 208 / 79.6 | 153 / 62.5 |
| UD-Q4_K_XL | 25.1 GB | 0.560 | 95 / 15.8 | 210 / 77.7 | 248 / 77.4 |
| int4 gs64 (`convert_qwen36.py`) | 25.2 GB | 0.599 | 124 / 17.1 | 903 / 94.6 | 949 / 99.0 |
| UD-Q3_K_XL | 18.5 GB | 0.661 | 73 / 15.8 | 748 / 95.9 | 745 / 113.8 |
| UD-IQ3_XXS | 14.5 GB | 0.859 | 59 / 15.0 | 755 / 90.3 | 696 / 120.0 |
| UD-Q2_K_XL | 13.6 GB | 0.864 | 64 / 16.6 | 802 / 97.7 | 734 / 128.1 |
| UD-IQ2_XXS | 11.9 GB | 1.045 | 67 / 17.7 | 811 / 95.8 | 738 / 133.0 |
| UD-IQ1_M | 11.4 GB | 1.139 | 65 / 17.3 | 816 / 95.8 | 743 / 131.3 |

Up to UD-Q3_K_XL every expert sits on the card. From UD-Q4_K_XL on the GGUFs'
do not, and the prompt falls to what the host pool and the CPU give; the
Vulkan chain's host pool keeps more decode than the CUDA tier there. The BF16
file's experts are not a type the CUDA chain computes: with `COLI_VULKAN`
unset a CUDA build hands such a file to the Vulkan chain on the same card
([gguf.md](gguf.md)); the CUDA column is its run with `COLI_VULKAN=0`, all on
the CPU. UD-IQ3_XXS costs as much quality as UD-Q2_K_XL for one more GB:
UD-Q3_K_XL is the smallest file that keeps most of it.

At the default 64K context the CUDA tier used to keep 1.9 GB for the full-attention layers' KV
mirrors as floats, which the chain holds as float16 ([the dense 27B](#the-fastest-defaults-the-mtp-head-a-long-context-a-smaller-card)):
with it counted at its size UD-Q4_K_XL's experts get 18.2 GB of the card instead of 16.4, 10143 of
12544 experts there instead of 9137. Through `coli serve`'s engine, the expert cache the engine sizes
(every expert in RAM on 62 GB), three short answers and an 1135-token prompt at 64K: 87.6-90.6 tok/s
with CUDA (the prompt at 1905 tok/s), 69.4-82.3 with Vulkan, 9.9-18.8 on a Ryzen 7 PRO 8700GE's CPU.
`coli setup` offers UD-Q4_K_XL and UD-Q3_K_XL (`flint`, `flint-q3`).

### Muse Spark Open

[meta-models/Muse-Spark-Open-816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B)
runs from its GGUFs ([unsloth/Muse-Spark-Open-816B-A42B-GGUF](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF),
UD-IQ1_S at 176 GB to UD-Q4_K_XL at 505 GB), text only. Its license lets you use,
change and redistribute it; a product that uses it shows "Built with Muse Spark
Open", and a model-as-a-service business past 20 million dollars a year needs an
agreement with Meta (LICENSE.md in the repository).

62 attention layers, hidden 8192, 128 query heads of 64 over 16 KV heads: 46
layers see a window of 2048 positions with RoPE, the other 16 every position
without it. What the engine adds for it (`model_type: muse_spark`, the GGUF's
`muse-spark`):

- an RMSNorm without a weight on the embedding, on every attention head's
  output and on the attention branch; the attention's gate is its own
  projection of the attention's input;
- a residual gate after attention and after the feed-forward:
  x = alpha * x + beta * branch;
- the router on the hidden width, its logits times 0.177, the top-8 of 256
  chosen on sigmoid + bias and weighted by the sigmoid; the experts at a width
  of 4096 between a projection down and one back up, normalised in front, and
  every expert's output scaled, then normalised, before the sum;
- the logits times 0.177, capped at 20 tanh(x / 20).

The published GGUFs hold q's and k's rows with each head's two halves
interleaved (rotary pairs adjacent); the engine puts them back at load, a
byte copy of whole rows, so every kernel rotates the halves as for the other
models (`Q36_GGUF_ROPE_PERM=0` keeps the file's order). The tokenizer is o200k's
split with tiktoken's rule that a piece in the vocabulary is that token
(`tests/test_qwen36_tokenizer_o200k.c`: HF's ids on 102 texts, on a fixture and
on the release's 202048 pieces).

The chat format is messages to recipients: the model writes `to=self` for its
reasoning, `to=commentary` for updates between tool calls, `to=user` for the
answer, and a function's name for a call, written as an `<atem:function_calls>`
block. The gateway renders the release's `chat_template.jinja` byte for byte
(`tests/test_muse_chat.py`; the template is not in the repository, its license
travels with every copy: `COLI_MUSE_TEMPLATE=path/to/chat_template.jinja` runs
the check), files the reasoning as `reasoning_content`, parses the calls with
the tools' schemas, and stops at `<|eot|>`. `reasoning_effort` sets the reasoning
strength (low 8, medium 32, high 256, xhigh 512, the template's default); the
template has no switch to turn reasoning off, so thinking off is low.

```bash
coli import Muse-Spark-Open-816B-A42B-UD-IQ1_S-00001-of-00005.gguf    # every part next to it
coli serve --model Muse-Spark-Open-816B-A42B-UD-IQ1_S.colibri
```

UD-IQ1_S (175.6 GB) on an RTX PRO 4000 (24 GB) with 62 GB of RAM and two NVMe
drives in an md array, through `coli serve`: a 303-token prompt (the template's
system message and a 120-word question) and 63 tokens, three runs each, tok/s:

| path | prompt | decode |
|---|---|---|
| Vulkan chain, tier and host pool | 5.0-5.3 | 1.55-1.58 |
| CUDA chain and tier | 3.5 | 1.34-1.40 |
| the CPU | 3.0 | 0.83-0.89 |

The dense part (17.3 GB of the file's blocks) sits on the card. The Vulkan tier
holds 193 experts there and about 3600 more in a 34.5 GB host pool the card
reads over PCIe; the RAM cache keeps 8 a layer, and the rest of the 15872 come
from the disk. A prompt touches nearly every expert of every layer, so it runs
at what the disk gives. On CUDA the experts the card does not hold are computed
on the CPU, a prompt's in one batch per expert.

`tools/make_muse_tiny.py` writes a tiny Muse Spark GGUF in the published
files' layout, rotary order included, and its greedy continuation (CI: `Linux
(generated qwen36 oracles)`): the CPU, the CUDA chain and tier, and the Vulkan
chain and tier give its tokens. With Q8_0 experts, `--act f32` writes Vulkan's
reference (it reads the experts' inputs as floats, the CPU and CUDA as int8),
and `--max-new 8 --min-gap 0.2` keeps the int8 one clear of the rounding that
differs from one CPU to the next. The Vulkan tier holds F32 experts as int8 per
32 (blocks it cannot read as the file has them), so Vulkan gives an F32
oracle's tokens with `COLI_VK_TIER=0`.

### LFM3-VL

[LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) runs as its
text model, from the published GGUFs ([LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF):
BF16, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, QAD-Q4_0) or from the checkpoint converted to
this engine's container (`tools/convert_qwen36.py`, the dense trunk then in int8, or
in int4 per 64 with `COLI_DENSE_BITS=4`). Its license is the LFM Open License v1.0
(LICENSE in the repositories). Pictures too: see [LFM3-VL's vision tower](#lfm3-vls-vision-tower).

24 layers, hidden 2048, a SwiGLU MLP of 7680 in every one. 13 are short gated
convolutions, 11 attention (16 query heads of 128 over 4 KV heads), 5 of them over
a window of 256 positions. What the engine adds for it (`model_type: lfm3`, the
GGUF's `lfm3`):

- a conv layer: in_proj to B, C and x, then C * conv(B * x), a causal convolution
  of 7 taps by channel whose last 6 inputs are the layer's state (the DeltaNet
  layers' ring, so snapshots, prefix reuse and several conversations keep it as
  they keep theirs), then out_proj;
- attention with an RMSNorm on every q and k head and one sigmoid gate per head,
  its own projection of the attention's input; RoPE at 1e6 on the full layers for
  the first 32 of a head's 64 frequencies (the published files say so in
  `rope_freqs`), at 1e4 on every frequency on the sliding ones;
- every branch normalised before its residual (the norms after the conv or the
  attention and after the MLP).

The tokenizer is Llama 3's split (digits by three) with whole pieces first; the
engine gives HF's ids on texts in six scripts, from the GGUF and from
`tokenizer.json`. The gateway renders the release's chat template byte for byte
(`tests/test_lfm3_chat.py`; the template is not in the repository, its license
travels with every copy: `COLI_LFM3_TEMPLATE=path/to/chat_template.jinja` runs the
check). Reasoning is on by default, as in the template (`<think>` opens every
answer; `enable_thinking: false` writes the closed pair); tool calls are the
`<tool_call><function=...>` blocks Qwen3.6 writes. A `developer` turn is the
system turn.

```bash
coli import LFM3-VL-2B-Q4_K_M.gguf
coli serve --model LFM3-VL-2B-Q4_K_M.colibri
```

Teacher-forced NLL (nats per token) over 1280 tokens after 256, two texts (the
model card, this repository's docs/qwen36.md and docs/gguf.md); the float32
reference is LiquidAI's own code:

| weights | model card | docs |
|---|---|---|
| float32, LiquidAI's code | 1.528173 | 4.065100 |
| F16 / BF16 GGUF, our container in f16 | 1.528213 | 4.065153 |
| Q8_0 | 1.533722 | 4.065982 |
| our container, int8 trunk | 1.543601 | 4.076783 |
| Q6_K | 1.606276 | 4.089019 |
| Q5_K_M | 1.537449 | 4.095028 |
| QAD-Q4_0 | 1.518271 | 4.070037 |
| Q4_K_M | 1.518874 | 4.154267 |
| our container, int4 per 64 (`COLI_DENSE_BITS=4`) | 1.302078 | 4.138606 |

The F16 file and the f16 container give the float32 answer token for token (32 of
32 greedy tokens, cache-free); the quantized ones part where its top two logits are
0.012 apart. On the model card int4 changes the model more than its NLL says: its
conv projections in int4 alone (the rest int8) take the NLL to 1.29, a float
simulation of the same rounding to 1.26, and on the docs keeping them int8 is
worse (4.29), so the number is the rounding's, not a reading error.

`tools/make_lfm3_tiny.py` writes a tiny LFM3 GGUF in the published files' layout
and its float32 greedy continuation (checked once against LiquidAI's code on the
same weights). The CPU, the CUDA chain and the Vulkan chain give its tokens with the
KV cache in float16 too, in a ring of the window's rows and with drafts; the Vulkan
chain on a partial chain too (`COLI_VK_CHAIN_LAYERS`), and in serve mode frame for
frame the CPU's, with pins, reused prefixes, prompts on the device and decode on the
CPU, and two conversations at once (`tests/vulkan_engines.sh`). With Q8_0 matrices
`--act f32` writes the GPUs' reference (they read the matrices' inputs as floats,
the CPU as int8); the CUDA chain takes a GGUF's blocks, not F32 matrices.

### LFM3-VL's vision tower

The engine runs LFM3-VL's tower and projector (`lfm3_vision.h`, transcribed from the
release's `modeling_lfm3_vl.py`): 14 layers of width 1024, 8 of them gated 2D
convolutions (in_proj to B, C and x, C times a depthwise 3 x 3 convolution of B * x
over the patch grid, out_proj) and 6 bidirectional attention layers (16 query heads
over 8 KV heads, an RMSNorm on every q and k head, an axial RoPE: half the
frequencies on the row, half on the column), a SwiGLU MLP of 2560 in each; then the
projector puts the four tokens of every 2 x 2 block side by side (a LayerNorm first),
4096 to 4096 with GELU, to the model's 2048. The gateway cuts a picture as the
release's processor does (patches of 16, two frames of a still picture, merge 2,
mean and std 0.5) and writes `<|vision_start|>`, one `<|image|>` a merged block,
`<|vision_end|>`; the text keeps its own positions around them.

The gateway's preprocessor needs Pillow and numpy (`pip install pillow numpy`); without them a
picture is answered with a 400 that says so.

The tower comes from the GGUF's `mmproj-LFM3-VL-2B-BF16.gguf` (`coli import` links one
it finds next to the model, `--mmproj` names one, `--no-mmproj` leaves it out;
`Q36_MMPROJ` over gguf.json's) or from the converted checkpoint (`tools/convert_qwen36.py`
copies it in bf16, `qwen36_meta.json` gets its shape). It runs on the CPU in float32,
whichever device runs the text model: on an RTX PRO 4000 machine's 14 cores a 512 x 384
picture (192 tokens) takes 0.67 s, a 1024 x 1024 one (1024 tokens) 5.9 s. A picture is
held to 1024 tokens (`LFM3_MAX_IMAGE_TOKENS`; the processor's own window reaches 16384):
the attention is quadratic in its patches, and a picture past the ceiling is shrunk,
not cropped.

Checked against a float32 transcription of the release's code on a real picture: the
rows within 1.4e-4 of their RMS from the mmproj and from the converted checkpoint
(5.6e-4 at 1024 tokens, the softmax summed in another order), and LFM3-VL-2B Q4_K_M
describes a test picture of a red circle, a blue square and a green triangle by their
colours and places on the CPU, the CUDA chain and the Vulkan chain alike.
`tools/make_lfm3_tiny.py --vision` writes a tiny tower as an mmproj and the rows it gives
for a picture; CI checks the engine's rows within 1e-4 and the continuation they lead to.

### The converter's tensor contract

Both checkpoints ship experts **fused** per layer (`mlp.experts.gate_up_proj`,
`mlp.experts.down_proj`), a one-layer multi-token-prediction head (`mtp.*`,
`mtp_num_hidden_layers: 1`), and the 35B additionally a vision tower
(`visual.*`). `tools/qwen36_tensor_kinds.py` classifies every tensor name
before the first shard is read: layer tensors, the `mtp.*` head and the
`visual.*` tower are converted into their own shards, and a name
the contract does not know stops the conversion. A converter that silently
drops what it does not recognise produces a container that loads and is
quietly missing a tensor; this one refuses instead (the GLM-5.3 precedent).
`tests/test_qwen36_tensor_kinds.py` pins the contract to both real indexes.

### Validating the 2.4T shape without a single weight

`tools/make_qwen36_tiny.py --geometry qwen38-2p4t` builds a fixture with the
2.4T's structural numbers at toy widths -- 92 layers, interval 4, 512 experts
top-10, 16:1 attention heads, 8:1 DeltaNet heads -- and rewrites the shard
into the real layout: fused experts plus an `mtp.*` head. The converter must
split the experts and carry the head, and the engine must match the transformers
reference token for token. CI runs it at cache capacities 1, 2 and 512, and
under ASan/UBSan. Locally:

```sh
cd c && make qwen36
python3 tools/make_qwen36_tiny.py --geometry qwen38-2p4t --seed 3 \
        --out q24 --ref-mode full --emit-ref q24/ref_full.json
python3 tools/convert_qwen36.py --model q24 --out q24_c --ebits 8
COLI_DENSE_I8=0 SNAP=q24_c ./qwen36 512 8 q24/ref_full.json
```

(`--seed 3`: the default seed collapses this geometry's reference to one
repeated token, which a shape error could still reproduce; seed 3 yields
twelve distinct tokens over sixteen.)

## `--ram` is not honoured by this engine

The engine reads no `RAM_GB`: `grep -c RAM_GB c/qwen36.c` returns 0, and passing
`--ram` changes nothing. Said here rather than left to be discovered, because a
flag that appears to work and does not is worse than one documented as
unsupported.

What sizes the expert cache instead depends on where the experts live. On the
CPU path they stream from the container on demand, through the LRU described at
the top of this page, and `--cap N` is the direct lever on how many slots per
layer that cache holds. On the CUDA expert tier (#713) the hot set is resident
in VRAM and `CUDA_EXPERT_GB` decides its size. Neither path consults the RAM
budget.

(Earlier revisions of this section said qwen36 does not stream experts at all,
which contradicted the description at the top of the page and was wrong for the
CPU path: `c/qwen36.c` reads experts on demand with `pread` plus
`posix_fadvise(DONTNEED)` and caches them LRU. Reported in #1444.)
