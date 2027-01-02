# Muse-Glimmer-1.5-30B engine (`c/muse_glimmer.c`)

A sibling engine for [Muse-Glimmer-1.5-30B](https://huggingface.co/models?search=muse-glimmer)
(a dense 29.6B text model, Apache-2.0), following the one-engine-per-family
pattern (`colibri.c`, `kimi_k3.c`, `inkling.c`, `glm53.c`). It shares `st.h`,
`json.h`, `tok.h`, `quant.h` and `gguf.h`, and touches nothing in the other
engines. The baseline is **CPU, text-only**: no MoE, no experts, no GPU tier —
every layer is attention plus a SwiGLU FFN, read in place from the GGUF.

```
make -C c muse_glimmer
SNAP=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ./c/muse_glimmer "Ciao, come stai?" --ngen 64
```

Or through the gateway, which is where the chat template and the tool protocol
live:

```
coli chat  --model <dir-or-gguf>
coli serve --model <dir-or-gguf>
coli web   --model <dir-or-gguf>
```

## Getting the model

The engine reads the GGUF in place (`gguf.h`, `SNAP=model.gguf`), or a
`gguf_import` folder that `tools/gguf_import.py` wrote (`ST_GGUF`: the folder
reads as the checkpoint). The reference container is
`Muse-Glimmer-1.5-30B-INT4-Q4_K`: **731 tensors** (3 global + 52 blocks × 14),
the Q4_K matrices kept in the file's ggml type, the norms F32 and stored as
`weight + 1`. KV keys are namespaced `muse-glimmer.*`, never `llama.*`.

## Architecture notes

Five pieces define the model:

**Dense, all the way down.** 52 layers, hidden 6656, intermediate 19968. No
routed experts, no shared experts, no DeltaNet: every layer is
`x += post_attn_norm(attn(pre_norm(x)))` then
`x += post_ffw_norm(ffn(ffn_norm(x)))`, with an RMSNorm (eps 1e-5) after the
token embeddings and a final `output_norm` (eps 1e-5) before the head.

**GQA 32/2.** 32 query heads over 2 KV heads, head_dim 128: q/k/v rows 4096
wide, kv rows 256 wide.

**Hybrid sliding window.** `layer_types[52]` comes from the GGUF's
`attention.sliding_window_pattern` — `[L, L, L, G] × 13`: 39 sliding-window
layers (window 2048, itself included) and 13 global ones. The SWA layers keep a
ring KV of the window; the global layers keep everything.

**RoPE on the SWA layers only.** Each layer carries its own theta
(`layer_rope_theta[52]`): base 500000.0 on the sliding layers, theta 0 — no
position encoding at all — on the global ones.

**Gated attention and QK-norm.** `sigmoid(W_gate x)` multiplies the attention
output *before* `o_proj` (`attn_gate` is `[hidden, heads*head_dim]`, not
`[hidden, hidden]`). Per-head RMSNorm runs on q and k; the checkpoint's
`qk_scale_factor` is carried by the loaded q_norm weight (synthesized at
conversion, the llama.cpp convention), so the engine applies a plain RMSNorm.

**Logits: scale first, then softcap.** The output multiplier
(0.19611613513818404) is applied FIRST, then the `final_logit_softcapping`
`tanh(x/20) * 20` — the llama.cpp `muse-glimmer.cpp` order. Reversing the two
is a different model.

## Speculative decoding

**There is no native MTP head in Muse-Glimmer-1.5.** The checkpoint's
tensor map is 731 tensors — 3 global plus 52 layers × 14 — with no
`mtp.*` or `nextn.*` entries; llama.cpp's `muse-glimmer.cpp` and the vLLM
recipe likewise ship no native draft head. Do not look for one: unlike
qwen36/qwen38, this family has nothing for `qwen36_mtp.h`-style heads to
bind to.

Speculation for this model comes **only** from the external DFlash-2
assistant drafter — a separate GGUF (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`,
81 tensors in the `dflash.*` namespace) loaded beside the target. That track
is not wired into this engine yet; when it lands it will gate through
`c/spec_draft.h` and a `MG_DFLASH` knob (default off). See the DFlash-2
follow-up below.

## Sampling and stopping

The model's own defaults are the engine's defaults: **temperature 1.0,
top-p 0.95, top-k 64** (`sample.h`). `COLI_TEMP` overrides the temperature for
probes; a served request's own `temperature` and `top_p` override per request
and are restored after. The stop set is the end-of-generation pair
**200001 (eos) / 200008 (eot)** — never `<|eom|>` — plus the tokenizer's
specials the model directory declares.

## Tools and reasoning

Tool calling is the ATEM protocol: the model emits an `<atem:function_calls>`
block whose entries are `<atem:invoke name="...">` elements with the call's
arguments; the gateway parses them (`parse_muse_glimmer_tool_calls` in
`openai_server.py`, pinned by `tests/test_muse_glimmer_chat.py`) and types the
parameters per the declared schema. Reasoning streams on its own **to=self
channel** (the gateway's MuseChannels), so thinking text never leaks into the
answer, and `enable_thinking` / `reasoning_effort` follow the template.

## Context limits

The checkpoint's `context_length` is 1048576, but KV for the 13 global layers
alone is ~3.4 GB at 1M tokens (f16), so the default stays conservative like
qwen36's: `MG_MAXT` (default **8192**) caps prompt + output, and the hard
ceiling `MG_MAXT` may not exceed is **131072** (1.5's gated budget).

## Environment

See `docs/ENVIRONMENT.md` for the table. The engine's own knobs:

| Env | Effect |
|---|---|
| `MG_MAXT=N` | KV/context capacity (default 8192, ceiling 131072) |
| `MG_ILV16=0\|1` | interleave the Q4_K rows in groups of 16 for the AVX2 kernels (default 0) — **planned, not yet functional**: the engine parses it but discards it until the serve-loop row cache lands |
| `MG_THREADS=N` | OpenMP team size (default `omp_tune`'s choice) |
| `MG_MMPROJ=P` | the vision tower's GGUF (`mmproj-*.gguf`); unset (or `0`): the engine stays text-only |
| `MG_MAX_IMAGE_TOKENS=N` | cap on the image's patch-token rows (default **1024**, ceiling **4096**); an image whose grid yields more tokens than the cap is **refused** (`BAD_IMAGE` error frame + stderr diagnostic), never silently truncated |
| `MG_DFLASH=P` | DFlash-2 drafter directory (HF safetensors dir produced by `c/tools/muse_glimmer_dflash_import.py`) — **planned, GPU-only, not yet functional**: the engine parses it and refuses it gracefully (stderr diagnostic, run continues text-only) until the CUDA verify path lands |

The shared family knobs apply as they do everywhere else: `COLI_KV_PREFIX`
(prefix reuse over `kv_prefix.h`), `COLI_PREFIX_LOG`, `COLI_PREFIX_STORE`, and
`COLI_ENV_DUMP`.

## CLI

```
muse_glimmer [model dir | model.gguf] [prompt] [--ngen N]   (SNAP=<...>)
```

`--help` prints the same. The one-shot path (`mg_gen`) streams greedy
generation; the serve loop (`mg_serve`) speaks the gateway's SUBMIT/DATA/DONE
frames (`serve_codec.h`) with prefix reuse (`kv_prefix.h`) and a CANCEL check
between tokens (`serve_poll.h`).

## Tests

```
make -C c muse-glimmer-tiny-check        # tiny random-weight oracle, token-exact
./c/tests/test_muse_glimmer_engine       # loader + forward checks
./c/tests/test_muse_glimmer_serve_framing  # SUBMIT/STOP/CANCEL framing, kv_prefix records
python3 tests/test_muse_glimmer_chat.py  # the ATEM tool-call protocol
```

`c/tools/make_muse_glimmer_tiny.py` builds the tiny fixture (numpy,
deterministic seed); the engine reproduces its oracle token for token.

## Planned follow-ups

The baseline is deliberately narrow. These are future tracks, **not
implemented**:

- **CUDA** — the dense matrices and the Q4_K kernels on the card, as the other
  engines' `CUDA=1` builds do.
- **Vulkan** — the same on a Vulkan 1.2 device.
- **Vision tower (mmproj)** — the family's picture input, if a release ships
  one; the engine is text-only today.
- **DFlash-2** — speculative decoding against the external drafter, as the
  other engines measure; the model's only speculation path (no native MTP —
  see [Speculative decoding](#speculative-decoding)). The GGUF→safetensors
  importer exists (`c/tools/muse_glimmer_dflash_import.py`) and the `MG_DFLASH`
  knob is registered (default OFF, refused gracefully); the runtime
  (df_tap wiring + multi-row verify) needs a GPU host.
- **MG_ILV16** — the Q4_K row interleave for the AVX2 kernels. The knob is
  parsed but discarded until the serve-loop row cache lands.

Until then, this engine is what it says: a correct, tested, CPU text-only
reader of the Muse-Glimmer-1.5 GGUF.