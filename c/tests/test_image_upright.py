"""#3433: a phone's upright photo is stored sideways with an EXIF Orientation tag.
Every image path turns it upright before measuring it."""

import io
import sys
import unittest
from pathlib import Path

C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C / "tools"))

try:
    from PIL import Image
    import numpy  # noqa: F401 - the preprocessors need it
except ImportError:   # pragma: no cover
    Image = None


def sideways_jpeg(width=64, height=32):
    """A width x height JPEG whose Orientation (6) says: turn it 90 degrees to see it."""
    picture = Image.new("RGB", (width, height), (200, 30, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    out = io.BytesIO()
    picture.save(out, "JPEG", exif=exif.tobytes())
    return out.getvalue()


@unittest.skipIf(Image is None, "needs Pillow and numpy")
class Upright(unittest.TestCase):
    def test_the_helper_applies_the_orientation(self):
        from image_upright import upright
        self.assertEqual(upright(Image.open(io.BytesIO(sideways_jpeg()))).size, (32, 64))
        plain = Image.new("RGB", (64, 32))
        self.assertEqual(upright(plain).size, (64, 32))

    def test_qwen38_preprocessing_sees_a_portrait(self):
        import qwen38_image
        _, grid_h, grid_w = qwen38_image.preprocess(sideways_jpeg(640, 320))
        self.assertGreater(grid_h, grid_w, (grid_h, grid_w))

    def test_every_decoder_turns_the_picture(self):
        for name in ("dsv41_image.py", "glm53_image.py", "inkling2_image.py",
                     "mistral_image.py", "qwen38_image.py"):
            self.assertIn("upright(", (C / "tools" / name).read_text(encoding="utf-8"), name)
        self.assertIn("upright(Image.open", (C / "openai_server.py").read_text(encoding="utf-8"))
        self.assertIn("exif_transpose", (C / "image_engine.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
