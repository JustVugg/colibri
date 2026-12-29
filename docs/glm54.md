# GLM-5.4 (`glm_loop`)

[GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) is Z.ai's 744B Loop
Transformer. The decoder has 78 stored layers: layers 0..25 run once (the
prelude), layers 26..53 run **twice** (the loop), and layers 54..77 run once
(the coda). One forward pass therefore executes 26 + 2 x 28 + 24 = **106 layer
slots**.

The GLM engine (`c/colibri.c`) runs this schedule on the CPU f32 path:
`colibri.c` was already GLM-5.2/5.3's engine, so no new binary is built. The
launcher sees `model_type` `glm_loop` / `glm_loop_text` (GLM-5.4's HF root and
text types) inside the `glm` family.

## Getting the model

The engine reads a converted container, not the HF snapshot. The GLM-5.2
converter recognises GLM-5.4 and hands the run to `tools/convert_glm54.py`:

```
python3 tools/convert_glm54.py --outdir /path/glm54_i4 --min-free-gb 60
# or, from an already downloaded snapshot:
python3 tools/convert_glm54.py --indir /path/GLM-5.4 --outdir /path/glm54_i4
```

Peak disk is the output plus one source shard at a time (the converter keeps a
`.glm54-progress.json` for resume). The released checkpoint is MXFP8
(`e4m3` weights with UE8M0 `1x32` block scales). The converter:

- folds the MXFP8 scales into the weights;
- quantizes routed experts to int4 group-scaled at 64 (`name` U8 nibbles +
  `name.qs` F32 scales, the GLM-5.2 container format);
- keeps the dense weights, shared experts, routers and norms as BF16/F32;
- maps `model.language_model.*` to the flat names `colibri.c` loads and writes
  the flattened text config (the HF config is kept as `config.hf.json`).

Not emitted yet: the vision tower (`model.visual.*`) and the MTP layer 78.
Inference is text-only and without speculative decoding.

## Running

```
coli chat --model /path/glm54_i4 --no-think
coli serve --model /path/glm54_i4
```

## What the loop does

- **Schedule.** Prelude layers 0..25 run once. The loop block 26..53 runs
  `loop_cycles` (2) times. Coda layers 54..77 run once. Each executed slot has
  its own KV cache row (`loop_prelude_layers + loop_cycles * loop_layers +
  loop_coda_layers` slots plus one spare row), so the second pass over a loop
  layer attends over its first-pass cache and its own cache.
- **Damp gate.** At the start of each loop pass, with `rmsnorm` without weight
  (bf16 epsilon 2^-7) over the hidden state `x`, `beta = sigmoid(w_c . norm(x)
  + b_c)` from `loop_region_gate_1_{c}.weight/bias`. At the end of the pass,
  `x = x_in + beta * (x - x_in)`.
- **Indexer.** The full/shared DSA indexer (`indexer_types`, 21 full layers of
  78, `index_topk` 2048) runs in the prelude, in the first pass of the loop
  block, and in the coda. Later loop passes run no indexer: they reuse the
  first pass's choice for the same layer over the first-pass cache, plus their
  own cache window of `loop_swa_window` (128) positions, in one softmax.
- **KV.** Float32 only. `KV8`, `KV_TQ` and `KV16` are turned off for loop
  models (the loop pass-1 dual-bank attention and slot-indexed cache are f32).
  GPU whole-forward chains (`COLI_CUDA_PIPE`, Vulkan chain, Metal fused layer)
  and GPU attention paths are disabled for loop models; the CPU path runs all
  slots. The expert cache and MoE routing still use the usual cache path.

## Limits

- CPU path only for the loop attention/forward schedule; the CUDA/Vulkan/Metal
  fused paths and quantized KV are not wired for the loop schedule yet.
- No vision tower and no MTP head yet; a `--mtp` pass is accepted as a no-op
  with a note, since the launcher's GLM convert flow passes that flag.
- Partial layer ranges are not supported for loop models.
- Converted container size is about the same as GLM-5.3 (~420 GB at int4-gs64
  experts; the dense weights are ~10-20 GB).
