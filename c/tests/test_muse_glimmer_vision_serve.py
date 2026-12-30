"""V7a: the Muse Glimmer serve-path vision test (the qwen38 pattern).

Two halves, mirroring test_qwen38_vision_serve.py's split between the gateway
and the engine:

  1. the gateway's picture expansion (openai_server.expand_muse_glimmer_images):
     a synthetic PIL image goes in as an image_url part, and the <|patch|> run
     comes out -- one placeholder per merged token, (patches, grid_h, grid_w)
     in the shape the engine's IMAGE frame takes.
  2. the engine's serve path: the c/muse_glimmer binary in SERVE=1 mode over
     the tiny fixture, with a tiny mmproj GGUF (built here, random weights,
     the loader's own geometry) named by MG_MMPROJ. An IMAGE frame carries the
     preprocessed patches; the SUBMIT's prompt is the <|patch|> token (200092)
     as a byte-tokenizer id. The engine must accept the frame, attach the
     picture rows and answer -- and a picture-less engine must refuse the same
     frame, the no-tower path V6 kept.

The fixture is random-init, so like test_muse_glimmer_serve_harness.py this
test pins the CHANNEL, not the content: the patches travel, the placeholder
run maps to the tower's rows, the turn completes. What the tower computes is
the V4 oracle's job (test_muse_glimmer_vision.c).
"""
import base64
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(C_DIR))
sys.path.insert(0, str(C_DIR / "tools"))
from prefix_serve_harness import ServeEngine, ensure_byte_tokenizer  # noqa: E402
import muse_glimmer_image  # noqa: E402
import openai_server as gw  # noqa: E402

ENGINE = C_DIR / ("muse_glimmer.exe" if sys.platform == "win32" else "muse_glimmer")
FIXTURE = Path(os.environ.get("MG_TINY52", "/tmp/mg-tiny52"))
SNAP = FIXTURE / "model"
MMPROJ = FIXTURE / "mmproj.gguf"

# The tiny mmproj's geometry: the loader reads depth/hidden/heads/inter/patch/merge and
# projection_dim from the KV, but out_hidden (6144) and proj_hidden (4096) are HARDCODED
# in mg_vision_load, and the projector lands feat [rows, hidden*merge^2] onto mm.0's
# [6144, 4096] -- so hidden must be 6144/4 = 1536 and the mm tensors full-size. Everything
# else stays tiny: depth 1, inter 128, projection_dim = the text model's hidden (64).
VH, VF, VHEADS, VDEPTH = 1536, 128, 16, 1
OUT_HIDDEN, PROJ_HIDDEN = 6144, 4096
PATCH, MERGE, GRID_H, GRID_W = 14, 2, 4, 4
TEXT_HIDDEN = 64
MG_IMAGE_TOKEN = "<|patch|>"
MG_IMAGE_TOKEN_ID = 200092


def synthetic_image():
    """A small deterministic RGB picture: gradient + blocks, well under any cap."""
    from PIL import Image
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:56, 0:56]
    pixels = np.stack([(x * 4) % 256, (y * 4) % 256,
                       (rng.standard_normal((56, 56)) * 40 + 128).clip(0, 255)],
                      axis=-1).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def build_mmproj(path):
    """A tiny mmproj GGUF the engine's mg_vision_load accepts: the clip.vision.*
    KV the loader reads plus every tensor it names, random F32 weights. Written
    with make_muse_glimmer_tiny's own writer so the fixture needs no package."""
    import tools.make_muse_glimmer_tiny as tiny
    g = np.random.default_rng(20261023)

    def r(*shape, std=0.15):
        return (g.standard_normal(shape) * std).astype(np.float32)

    D, F, P = VH, VF, PATCH
    PD = 3 * P * P
    z = lambda *shape: np.zeros(shape, np.float32)   # the big projector is zeros: the test
    w = {                                            # pins the channel, not the numbers
        "v.pre_ln.weight": np.ones(D, np.float32), "v.pre_ln.bias": z(D),
        "v.post_ln.weight": np.ones(D, np.float32), "v.post_ln.bias": z(D),
        # the two temporal slabs, each [P, P, 3, D] flat with D contiguous
        "v.patch_embd.weight": r(P, P, 3, D, std=0.3),
        "v.patch_embd.weight.1": r(P, P, 3, D, std=0.3),
        "v.position_embd.weight": r(D, 32 * 32, std=0.3),
        "mm.0.weight": z(OUT_HIDDEN, PROJ_HIDDEN),   # [out_hidden, proj_hidden]
        "mm.1.weight": z(PROJ_HIDDEN, PROJ_HIDDEN),  # [proj_hidden, proj_hidden]
        "mm.2.weight": z(TEXT_HIDDEN, PROJ_HIDDEN),  # [text_hidden, proj_hidden]
    }
    for layer in range(VDEPTH):
        p = f"v.blk.{layer}."
        w[p + "ln1.weight"] = np.ones(D, np.float32)
        w[p + "ln1.bias"] = z(D)
        w[p + "ln2.weight"] = np.ones(D, np.float32)
        w[p + "ln2.bias"] = z(D)
        w[p + "attn_q.weight"] = r(D, D, std=0.3)
        w[p + "attn_q.bias"] = z(D)
        w[p + "attn_k.weight"] = r(D, D, std=0.3)
        w[p + "attn_k.bias"] = z(D)
        w[p + "attn_v.weight"] = r(D, D, std=0.3)
        w[p + "attn_v.bias"] = z(D)
        w[p + "attn_out.weight"] = r(D, D, std=0.3)
        w[p + "attn_out.bias"] = z(D)
        w[p + "ffn_up.weight"] = r(F, D, std=0.3)
        w[p + "ffn_up.bias"] = z(F)
        w[p + "ffn_down.weight"] = r(D, F, std=0.3)
        w[p + "ffn_down.bias"] = z(D)
    U32, F32, STR = 4, 6, 8
    kv = [("general.architecture", STR, "clip"), ("general.type", STR, "mmproj"),
          ("clip.vision.block_count", U32, VDEPTH),
          ("clip.vision.embedding_length", U32, VH),
          ("clip.vision.attention.head_count", U32, VHEADS),
          ("clip.vision.feed_forward_length", U32, VF),
          ("clip.vision.patch_size", U32, PATCH),
          ("clip.vision.spatial_merge_size", U32, MERGE),
          ("clip.vision.projection_dim", U32, TEXT_HIDDEN),
          ("clip.vision.attention.layer_norm_epsilon", F32, 1e-5)]
    tensors = [(name, 0, list(reversed(t.shape)), t.tobytes()) for name, t in w.items()]
    Path(path).write_bytes(tiny._gguf_bytes(kv, tensors))


def ensure_fixture():
    """The text fixture (as test_muse_glimmer_serve_harness.py lays it out) plus
    the tiny mmproj beside it."""
    if not (FIXTURE / "model.gguf").exists():
        subprocess.run([sys.executable, "tools/make_muse_glimmer_tiny.py",
                        "--out", str(FIXTURE), "--layers", "52", "--seed", "20261022"],
                       cwd=str(C_DIR), check=True, capture_output=True)
    SNAP.mkdir(parents=True, exist_ok=True)
    (SNAP / "gguf.json").write_text(json.dumps({"gguf": "../model.gguf"}))
    (SNAP / "config.json").write_text(json.dumps(
        {"eos_token_id": 200001, "eot_token_id": 200008}))
    ensure_byte_tokenizer(SNAP)
    # <|patch|> as an added token: tok_encode matches added tokens on the raw
    # bytes, so the SUBMIT payload can carry the literal placeholder and the
    # engine's MG_IMAGE_TOKEN (200092) check sees the run it must map.
    tok_path = SNAP / "tokenizer.json"
    tok = json.loads(tok_path.read_text())
    if not any(t.get("content") == MG_IMAGE_TOKEN for t in tok["added_tokens"]):
        tok["added_tokens"].append({"id": MG_IMAGE_TOKEN_ID,
                                    "content": MG_IMAGE_TOKEN, "special": True})
        tok_path.write_text(json.dumps(tok))
    if not MMPROJ.exists():
        build_mmproj(MMPROJ)


def read_until_done(engine, rid):
    """Read frames until rid's DONE: (DATA payload bytes, DONE fields, ERROR lines)."""
    data, errors = [], []
    while True:
        line = engine.p.stdout.readline()
        if not line:
            raise RuntimeError("engine closed mid-request:\n" + "".join(engine._err)[-2000:])
        text = line.decode("latin-1").rstrip("\n")
        fields = text.split(" ")
        if fields[0] == "DATA":
            data.append(engine.p.stdout.read(int(fields[2])))
            engine.p.stdout.readline()          # the newline after the payload
        elif fields[0] == "ERROR" and fields[1] == rid:
            return b"", fields, errors
        elif fields[0] == "ERROR":
            errors.append(text)
        elif fields[0] == "DONE" and fields[1] == rid:
            return b"".join(data), fields, errors


@unittest.skipUnless(ENGINE.exists(), "muse_glimmer is not built")
class MuseGlimmerVisionServeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_fixture()

    def spawn(self, **env):
        engine = ServeEngine(ENGINE, [], dict({"SNAP": str(SNAP), "SERVE": "1",
                                               "COLI_TEMP": "0"}, **env))
        self.addCleanup(engine.close)
        return engine

    # -- the gateway half: image_url part -> <|patch|> run + IMAGE-frame shape --

    def test_gateway_expands_image_to_patch_run(self):
        data = synthetic_image()
        uri = "data:image/png;base64," + base64.b64encode(data).decode()
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "what is this? "},
            {"type": "image_url", "image_url": {"url": uri}}]}]
        rewritten, images = gw.expand_muse_glimmer_images(messages, str(SNAP))
        self.assertEqual(len(images), 1)
        patches, grid_h, grid_w = images[0]
        tokens = (grid_h // MERGE) * (grid_w // MERGE)
        self.assertGreater(tokens, 0)
        self.assertEqual(grid_h % MERGE, 0)
        self.assertEqual(grid_w % MERGE, 0)
        # one temporal copy per patch: the engine repeats the slabs like the processor
        self.assertEqual(patches.shape, (grid_h * grid_w, 3 * PATCH * PATCH))
        self.assertEqual(patches.dtype, np.float32)
        # the text keeps its words and gains exactly one <|patch|> per merged token
        text = rewritten[0]["content"]
        self.assertIn("what is this?", text)
        self.assertEqual(text.count(MG_IMAGE_TOKEN), tokens)
        self.assertTrue(text.endswith(MG_IMAGE_TOKEN * tokens))

    # -- the engine half: IMAGE frame + SUBMIT over the byte protocol --

    def test_image_frame_attaches_and_engine_answers(self):
        data = synthetic_image()
        patches, grid_h, grid_w = muse_glimmer_image.preprocess(data, str(SNAP))
        # The engine's BAD_IMAGE check wants temporal=2 slabs per patch (the
        # preprocessor emits one copy; the frame carries the repetition).
        blob = np.ascontiguousarray(
            np.concatenate([patches, patches], axis=1), dtype=np.float32).tobytes()
        tokens = (grid_h // MERGE) * (grid_w // MERGE)
        prompt = (MG_IMAGE_TOKEN * tokens).encode()   # tok_encode -> 200092 x tokens
        engine = self.spawn(MG_MMPROJ=str(MMPROJ))
        engine.p.stdin.write(
            f"IMAGE v1 {len(blob)} {grid_h} {grid_w}\n".encode() + blob + b"\n")
        engine.p.stdin.write(
            f"SUBMIT v1 0 {len(prompt)} 4 0 1\n".encode() + prompt + b"\n")
        engine.p.stdin.flush()
        payload, fields, errors = read_until_done(engine, "v1")
        self.assertEqual(errors, [], f"engine errored: {errors}")
        self.assertEqual(fields[0], "DONE")
        self.assertGreater(len(payload), 0, "the engine answered nothing")

    def test_image_without_tower_is_refused(self):
        """V6's no-tower path: MG_MMPROJ unset, the engine stays text-only and
        the IMAGE frame is refused, not silently dropped."""
        data = synthetic_image()
        patches, grid_h, grid_w = muse_glimmer_image.preprocess(data, str(SNAP))
        blob = np.ascontiguousarray(patches, dtype=np.float32).tobytes()
        engine = self.spawn(MG_MMPROJ="0")
        caps = ""   # READY, STAT and CAPS arrive in whatever order the engine writes them
        for _ in range(4):
            line = engine.p.stdout.readline().decode("latin-1")
            if line.startswith("CAPS"):
                caps = line
                break
        self.assertIn("vision=0", caps)
        engine.p.stdin.write(
            f"IMAGE v2 {len(blob)} {grid_h} {grid_w}\n".encode() + blob + b"\n")
        engine.p.stdin.flush()
        line = ""   # a periodic STAT frame may precede the ERROR
        for _ in range(8):
            candidate = engine.p.stdout.readline().decode("latin-1").rstrip("\n")
            if candidate.startswith("ERROR"):
                line = candidate
                break
        self.assertTrue(line.startswith("ERROR"), f"expected an ERROR frame, got: {line!r}")
        self.assertIn("no vision tower", line)


if __name__ == "__main__":
    unittest.main()