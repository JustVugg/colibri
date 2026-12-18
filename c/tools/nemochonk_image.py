#!/usr/bin/env python3
"""A picture to the patches NemoChonk's vision tower reads (mistral_vision.h, the converter's mmproj.gguf).

The tower is Mistral Large 4's (Pixtral, patch 14, a 2 x 2 merge); the picture's preparation is the
release's processor, mistral_common's image encoder (2.0), which differs from tools/mistral_image.py's
in two places:
  1. the longest side capped at 1540 pixels rounds the other side to the nearest integer (Python's
     round, half to even), not down; each side then up to a multiple of patch * merge (28);
  2. the resize is OpenCV's INTER_AREA on the float pixels (0..255): an exact box average going down,
     OpenCV's two-tap rule going up. Done here as two weight matrices, one per axis, so neither
     OpenCV nor a rounding to 8 bits stands between the picture and the tower.
A transparent picture is laid on white first, as the release does. Then 1/255, CLIP's mean and std,
and the 14 x 14 patches in row-major order of the patch grid (channel, row, column), as
tools/mistral_image.py cuts them.

`max_tokens` is ours, not the release's: past it the picture is shrunk, never cropped (the tower runs on
the CPU, quadratic in the patches).

USE:
  python3 tools/nemochonk_image.py picture.png --json
  python3 tools/nemochonk_image.py picture.png --out patches.f32
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mistral_image import LONGEST_EDGE, MEAN, MERGE, PATCH, STD, load_config, patchify, placeholder  # noqa: E402,F401

MAX_TOKENS = 256   # merged tokens; NC_MAX_IMAGE_TOKENS changes it in the gateway


def canvas(height, width, patch=PATCH, merge=MERGE, longest_edge=LONGEST_EDGE, max_tokens=None):
    """(canvas height, canvas width, grid_h, grid_w): the release's sizes, then our ceiling."""
    if height < 1 or width < 1:
        raise ValueError("an empty picture")
    unit = patch * merge
    ratio = max(height / longest_edge, width / longest_edge)
    if ratio > 1:
        height, width = max(round(height / ratio), 1), max(round(width / ratio), 1)
    while True:
        gh, gw = (height - 1) // unit + 1, (width - 1) // unit + 1
        if not max_tokens or gh * gw <= max_tokens or (height <= unit and width <= unit):
            return gh * unit, gw * unit, gh, gw
        shrink = math.sqrt(max_tokens / (gh * gw))
        height, width = max(1, int(math.floor(height * shrink))), max(1, int(math.floor(width * shrink)))


def area_weights(src, dst, numpy):
    """[dst, src]: OpenCV's INTER_AREA along one axis. Going down each output pixel averages the source
    span it covers, the edge pixels by the part of them inside it; going up it takes two taps, OpenCV's
    rule (the fraction past the source pixel's right edge, in output pixels)."""
    w = numpy.zeros((dst, src), dtype=numpy.float64)
    if src == dst:
        numpy.fill_diagonal(w, 1.0)
        return w
    scale = src / dst
    if src > dst:
        for d in range(dst):
            lo, hi = d * scale, min((d + 1) * scale, float(src))
            for s in range(int(math.floor(lo)), min(src, int(math.ceil(hi)))):
                part = min(hi, s + 1.0) - max(lo, float(s))
                if part > 0:
                    w[d, s] = part / scale
        return w
    inv = dst / src
    for d in range(dst):
        s = int(math.floor(d * scale))
        f = (d + 1) - (s + 1) * inv
        f = 0.0 if f <= 0 else f - math.floor(f)
        if s >= src - 1:
            s, f = src - 1, 0.0
        w[d, s] += 1.0 - f
        if f > 0:
            w[d, s + 1] += f
    return w


def rgb(image, numpy):
    """the picture in RGB as float [H, W, 3] (0..255), a transparent one on white"""
    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = numpy.asarray(image.convert("RGBA"), dtype=numpy.float64)
        alpha = rgba[..., 3:4] / 255.0
        return rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)
    return numpy.asarray(image.convert("RGB"), dtype=numpy.float64)


def preprocess(source, model_dir=None, max_tokens=None):
    """A picture (path, bytes or PIL image) -> (patches float32 [P, 588], grid_h, grid_w)."""
    try:
        import numpy
        from PIL import Image
    except ImportError as exc:                    # pragma: no cover
        raise ImportError(f"NemoChonk's pictures need Pillow and numpy: {exc}") from exc
    settings = load_config(model_dir)
    patch = int(settings.get("patch_size", PATCH))
    merge = int(settings.get("spatial_merge_size", MERGE))
    longest = int(settings.get("longest_edge", LONGEST_EDGE))
    mean = numpy.array(settings.get("image_mean", MEAN), dtype=numpy.float64)
    std = numpy.array(settings.get("image_std", STD), dtype=numpy.float64)
    if isinstance(source, (bytes, bytearray)):
        import io
        source = io.BytesIO(source)
    image = Image.open(source) if not hasattr(source, "mode") else source
    pixels = rgb(image, numpy)                                                   # [H, W, 3]
    height, width = pixels.shape[:2]
    target_h, target_w, gh, gw = canvas(height, width, patch, merge, longest, max_tokens)
    planes = pixels.transpose(2, 0, 1)                                           # [3, H, W]
    if (target_h, target_w) != (height, width):
        planes = area_weights(height, target_h, numpy) @ planes @ area_weights(width, target_w, numpy).T
    planes = (planes / 255.0 - mean[:, None, None]) / std[:, None, None]
    return patchify(planes.astype(numpy.float32), numpy, patch), gh, gw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture")
    parser.add_argument("--model-dir", default=None, help="a folder with preprocessor_config.json")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--out", default=None, help="write the patches here, raw float32")
    parser.add_argument("--json", action="store_true", help="print the grid and the placeholder's size")
    args = parser.parse_args()
    patches, gh, gw = preprocess(args.picture, args.model_dir, args.max_tokens)
    if args.out:
        patches.tofile(args.out)
    info = {"grid_h": gh, "grid_w": gw, "patch_rows": gh * MERGE, "patch_cols": gw * MERGE,
            "patches": int(patches.shape[0]), "tokens": gh * (gw + 1)}
    print(json.dumps(info) if args.json else f"{gh} x {gw} merged tokens, {patches.shape[0]} patches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
