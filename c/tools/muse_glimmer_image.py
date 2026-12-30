#!/usr/bin/env python3
"""Da un'immagine alle patch che la torre vision di Muse Glimmer si aspetta.

Il motore C prende patch gia' estratte e non sa niente di JPEG, di
ridimensionamenti o di normalizzazioni: quel lavoro sta qui, dove Python c'e'
gia' per il template di chat e per il gateway.

Cosa fa, nell'ordine del processore ufficiale (`MuseGlimmerImageProcessor`):

  1. decodifica e converte in RGB
  2. sceglie la tela con smart_resize -- a differenza di Qwen3.8 la tela NON e'
     allineata a un multiplo di patch: si sceglie la griglia di patch (h, w) piu'
     vicina al rapporto dell'immagine sotto un tetto in TOKEN (default 4096), e
     la tela e' griglia x patch. Niente finestra in pixel, niente allineamento.
  3. ridimensiona (il riferimento usa LANCZOS con antialias; qui Pillow),
     riscala di 1/255 e normalizza con le costanti ImageNet
  4. spezza in patch nell'ordine del processore: riga per riga (raster, NON a
     blocchi di merge -- il merge lo fa la torre con il pixel_shuffle), e dentro
     ogni patch l'ordine e' (temporale, canale, riga, colonna): a differenza di
     GLM-5.3 e Qwen3.8 il canale sta DOPO la ripetizione temporale.

La ripetizione temporale: il processore espande ogni patch 2D con
temporal_patch_size=2 copie identiche, perche' il conv3d del patch embedder
somma le slab temporali nel suo peso. Qui si emette una sola copia per patch e
si dichiara `temporal=1` nel JSON: il motore C ripete le slab come fa il
processore. La geometria (griglia, numero di patch, byte per patch) e' identica.

Un avvertimento onesto sul punto 3, identico a quello di Qwen3.8: il
riferimento ridimensiona con torchvision, e qui si usa Pillow. Geometria,
ordine delle patch e normalizzazione sono identici e verificati contro il
riferimento; i valori dei pixel differiscono di quanto differiscono due
ricampionatori, che il test misura e scrive invece di dichiararlo zero.

USO:
  python3 tools/muse_glimmer_image.py foto.jpg --out patches.f32
  python3 tools/muse_glimmer_image.py foto.jpg --json          # solo la griglia
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
try:
    from image_upright import upright   # EXIF Orientation (#3433)
except ImportError:   # imported as tools.muse_glimmer_image
    from tools.image_upright import upright

PATCH = 14
MERGE = 2
TEMPORAL = 2
# Il tetto del processore ufficiale, in token FUSI (dopo il merge 2x2): un
# 1080p sta sotto, un'immagine enorme viene rimpicciolita mantenendo il
# rapporto. E' un tetto in AREA di griglia, non in pixel di tela.
MAX_IMAGE_TOKENS = 4096
# Costanti ImageNet standard, come nel processore ufficiale (non 0.5/0.5).
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def smart_resize(height, width, *, patch_size=PATCH, max_tokens=MAX_IMAGE_TOKENS):
    """La tela (h, w) in pixel, dalla griglia di patch piu' vicina al rapporto.

    Aritmetica identica al `smart_resize` del processore ufficiale: si divide
    per patch, si limita l'area in token mantenendo il rapporto, si provano le
    quattro combinazioni floor/ceil e si tiene quella che minimizza
    |h/w - altezza/larghezza| fra quelle che stanno sotto il tetto. La tela e'
    griglia x patch: NON allineata a un multiplo di merge, a differenza di
    Qwen2-VL -- la torre qui non pretende tele multiple di merge perche' il
    pixel_shuffle lavora su griglie non quadrate.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"dimensioni non valide: {width}x{height}")
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = set(itertools.product(
        [math.floor(ideal_h), math.ceil(ideal_h)],
        [math.floor(ideal_w), math.ceil(ideal_w)]))
    candidates = [(gh, gw) for gh, gw in candidates
                  if gh >= 1 and gw >= 1 and gh * gw <= max_tokens]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    grid_h, grid_w = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return grid_h * patch_size, grid_w * patch_size


def patchify(pixels, numpy, patch=PATCH, temporal=1):
    """[3, H, W] normalizzato -> [griglia, temporal*3*patch*patch], ordine torre.

    Ordine raster (riga per riga), NON a blocchi di merge: Muse Glimmer fa il
    merge con un pixel_shuffle dentro la torre, dopo l'ultimo blocco. Dentro
    ogni patch l'ordine e' (temporale, canale, riga, colonna) -- il canale sta
    DOPO la ripetizione temporale, il contrario di GLM-5.3/Qwen3.8.
    `temporal=1` emette una copia per patch: il conv3d del patch embedder somma
    le slab, quindi N copie identiche danno lo stesso vettore di N/2."""
    channels, height, width = pixels.shape
    grid_h, grid_w = height // patch, width // patch
    patches = pixels.reshape(channels, grid_h, patch, grid_w, patch)
    # [gh, gw, C, p, p] -> [gh, gw, temporal, C, p, p] -> [gh*gw, temporal*C*p*p]
    patches = patches.transpose(1, 3, 0, 2, 4)
    patches = numpy.repeat(patches[:, :, None, :, :, :], temporal, axis=2)
    return numpy.ascontiguousarray(
        patches.reshape(grid_h * grid_w, temporal * channels * patch * patch),
        dtype=numpy.float32), grid_h, grid_w


def load_config(model_dir):
    """I parametri veri del checkpoint, quando ci sono.

    preprocessor_config.json e' la fonte giusta, ma un export che non ce l'ha ha
    comunque la geometria nel config del modello: patch, merge e ripetizione
    temporale devono venire dal modello che si sta usando, non da costanti
    scritte qui, o su un checkpoint con una geometria diversa si taglierebbero
    patch della misura sbagliata senza che nulla protesti."""
    settings = {}
    if not model_dir:
        return settings
    root = Path(model_dir)
    processor = root / "preprocessor_config.json"
    raw = json.loads(processor.read_text()) if processor.exists() else None
    if isinstance(raw, dict):
        for key in ("patch_size", "merge_size", "temporal_patch_size",
                    "image_mean", "image_std", "max_image_tokens"):
            if key in raw:
                settings[key] = raw[key]
    config = root / "config.json"
    if config.exists():
        vision = json.loads(config.read_text()).get("vision_config") or {}
        for their, ours in (("patch_size", "patch_size"),
                            ("merge_size", "merge_size"),
                            ("patch_temporal", "temporal_patch_size")):
            if their in vision:
                settings.setdefault(ours, vision[their])
    return settings


def preprocess(source, model_dir=None, max_tokens=None):
    """Immagine -> (patch float32, grid_h, grid_w).

    `max_tokens` e' un tetto NOSTRO, non del checkpoint: rimpicciolisce la tela
    sotto il tetto ufficiale quando serve, non ritaglia. Quello che si perde e'
    dettaglio, non pezzi di immagine."""
    try:
        import numpy
        from PIL import Image
    except ImportError as exc:                    # pragma: no cover
        raise ImportError(f"serve Pillow e numpy: {exc}") from exc   # not SystemExit: the gateway answers 400

    settings = load_config(model_dir)
    patch = int(settings.get("patch_size", PATCH))
    temporal = int(settings.get("temporal_patch_size", TEMPORAL))
    mean = tuple(settings.get("image_mean", MEAN))
    std = tuple(settings.get("image_std", STD))
    cap = int(settings.get("max_image_tokens", MAX_IMAGE_TOKENS))
    if max_tokens:
        cap = min(cap, int(max_tokens))

    # The gateway hands over the bytes of a data: URI; Image.open would read
    # them as a file name ("embedded null byte"), as glm53_image already knew.
    if isinstance(source, (bytes, bytearray)):
        import io
        source = io.BytesIO(source)
    image = Image.open(source) if not hasattr(source, "mode") else source
    image = upright(image).convert("RGB")
    width, height = image.size
    target_h, target_w = smart_resize(height, width, patch_size=patch,
                                      max_tokens=cap)
    if (target_w, target_h) != (width, height):
        image = image.resize((target_w, target_h), Image.LANCZOS)

    pixels = numpy.asarray(image, dtype=numpy.float32) / 255.0     # [H, W, 3]
    pixels = (pixels - numpy.array(mean, dtype=numpy.float32)) / numpy.array(
        std, dtype=numpy.float32)
    pixels = numpy.ascontiguousarray(pixels.transpose(2, 0, 1))    # [3, H, W]
    # Una copia per patch: il conv3d somma le slab temporali, N copie identiche
    # danno lo stesso vettore. Il JSON dichiara temporal=1 per questo.
    return patchify(pixels, numpy, patch=patch, temporal=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=None,
                        help="cartella del checkpoint, per prendere la geometria vera")
    parser.add_argument("--out", type=Path, default=None, help="patch float32 grezze")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="solo la griglia, su stdout")
    arguments = parser.parse_args()

    try:
        patches, grid_h, grid_w = preprocess(arguments.image, arguments.model,
                                             arguments.max_tokens)
    except ImportError as missing:
        print(missing, file=sys.stderr)
        return 1
    if arguments.json:
        print(json.dumps({"grid_h": grid_h, "grid_w": grid_w,
                          "patches": int(patches.shape[0]),
                          "features": int(patches.shape[1]),
                          "temporal": 1,
                          "tokens": grid_h * grid_w // (MERGE * MERGE)}))
    if arguments.out:
        arguments.out.write_bytes(patches.tobytes())
        print(f"{patches.shape[0]} patch x {patches.shape[1]} -> {arguments.out}",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())