#!/usr/bin/env python3
"""Fixture e oracolo per la torre vision di Muse Glimmer, senza scaricare i pesi.

La torre viene costruita da `MuseGlimmerVisionModel` upstream con dimensioni
minuscole e pesi casuali deterministici, e il suo forward viene registrato. Il
motore C legge la stessa fixture e deve produrre gli stessi numeri.

Perche' la torre viene isolata dal modello di testo invece di generare una
fixture multimodale intera: la torre ha una geometria sua (posizioni apprese
interpolate con grid_sample align_corners=False e padding zeros, RoPE assiale
2D con offset di posizione +1, finestre di attenzione, pixel_shuffle del
merge) e sbagliarne un pezzo si vede come uno scarto piccolo dopo il merger,
non come un errore.

Differenze di Muse Glimmer rispetto a Qwen3.8 che la fixture deve esercitare:

  - le posizioni apprese si interpolano con align_corners=FALSE e padding
    "zeros" (grid_sample), non con bilineare align_corners=true;
  - la griglia delle patch e' RASTER, non a blocchi di merge: il merge 2x2
    arriva dopo, come pixel_shuffle;
  - l'attenzione alterna blocchi window/full (qui con depth 2 escono due
    full_attention, perche' l'ultimo e' sempre full);
  - dentro ogni patch il canale sta DOPO la ripetizione temporale.

La scala dei pesi NON e' un dettaglio estetico (lezione qwen38): a 0.05 i
prodotti q.k escono praticamente uniformi e l'attenzione smette di dipendere
dai punteggi -- una torre SENZA RoPE passava il confronto. A 0.6 i punteggi
hanno un intervallo vero e la rope si vede.

La fixture NON richiede il checkpoint: qualche centinaio di kB, sotto 1 MB.
Serve solo transformers (la classe esiste dalla 5.15 dev; se mancasse, il
fallback e' la reference costruita a mano -- non serve per ora).

USO:
  python3 tools/make_muse_glimmer_vision_tiny.py --out ./muse_glimmer_vision_tiny
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SEED = 20261229
DEPTH = 2
HIDDEN = 64
HEADS = 4
INTERMEDIATE = 128
PATCH = 14
TEMPORAL = 2
MERGE = 2
POS_SIDE = 4          # tabella posizioni apprese 4x4, piu' piccola della griglia
GRID_H = 4
GRID_W = 4


def build(out: Path, *, grid_h=GRID_H, grid_w=GRID_W, seed=SEED):
    import torch
    from safetensors.torch import save_file
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerVisionConfig)
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerVisionModel)

    # Piccole ma non degeneri: piu' di una testa perche' lo split per testa e'
    # un punto in cui si sbaglia, due blocchi perche' con uno solo un residuo
    # scambiato non si vede, e una griglia 4x4 perche' con 2x2 il merge
    # coprirebbe tutta l'immagine e l'ordine raster non verrebbe esercitato.
    config = MuseGlimmerVisionConfig(
        num_hidden_layers=DEPTH, hidden_size=HIDDEN,
        num_attention_heads=HEADS, intermediate_size=INTERMEDIATE,
        patch_size=PATCH, patch_temporal=TEMPORAL, merge_size=MERGE,
        pos_emb_height=POS_SIDE, pos_emb_width=POS_SIDE,
        hidden_act="gelu",
    )
    torch.manual_seed(seed)
    model = MuseGlimmerVisionModel(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.6)

    features = TEMPORAL * 3 * PATCH * PATCH
    pixels = torch.randn(grid_h * grid_w, features,
                         generator=torch.Generator().manual_seed(seed + 1))
    grid = torch.tensor([[1, grid_h, grid_w]])

    # Anche l'uscita PRIMA del pixel_shuffle: se solo quella combacia il difetto
    # e' nel merge, se non combacia nessuna delle due e' nei blocchi.
    captured = {}
    handle = model.ln_post.register_forward_hook(
        lambda mod, args, output: captured.setdefault("pre_merge", output.detach()))
    with torch.no_grad():
        result = model(pixels, grid_thw=grid)
    handle.remove()
    pre_merge = captured["pre_merge"]

    out.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().contiguous().to(torch.float32)
               for k, v in model.state_dict().items()}
    tensors["input.pixel_values"] = pixels.contiguous()
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(
        {"model_type": "muse_glimmer_vision", "vision_config": config.to_dict()},
        indent=2, sort_keys=True, default=str))

    reference = {
        "schema_version": 1,
        "source": "transformers",
        "seed": seed,
        "grid_thw": grid.tolist(),
        "features": features,
        "input_shape": list(pixels.shape),
        "tokens": int(result.last_hidden_state.shape[0]),
        "out_hidden": int(result.last_hidden_state.shape[1]),
        "output": result.last_hidden_state.flatten().tolist(),
        "pre_merge": pre_merge.flatten().tolist(),
        "pre_merge_shape": list(pre_merge.shape),
        "hidden_size": HIDDEN,
    }
    (out / "ref_vision.json").write_text(json.dumps(reference))
    size = sum(p.stat().st_size for p in out.iterdir())
    print(f"  fixture: {len(tensors)} tensori, griglia {grid_h}x{grid_w}, "
          f"{reference['tokens']} token da {reference['out_hidden']}, "
          f"{size / 1024:.0f} kB")
    print(f"  scritta in {out}")
    return reference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grid-h", type=int, default=GRID_H)
    parser.add_argument("--grid-w", type=int, default=GRID_W)
    arguments = parser.parse_args()
    try:
        build(arguments.out, grid_h=arguments.grid_h, grid_w=arguments.grid_w)
    except ImportError as exc:
        raise SystemExit(f"serve transformers e safetensors: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())