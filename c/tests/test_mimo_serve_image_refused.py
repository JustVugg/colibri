"""mimo serve: an IMAGE belongs to the SUBMIT after it, and a SUBMIT the engine refuses takes
its image with it (#3476). Before, a refused SUBMIT (a bad slot, a busy one, a bad header) left
the image pending, and the next text-only request was refused as BAD_IMAGE -- or, with the
right number of pads, answered about the other request's picture. Both serve loops: KV_SLOTS=1
and the mux of KV_SLOTS=2 (which on Windows also needs a binary stdin to read the picture at all).
And the CLI refuses a --grid side vision_run cannot merge (#3487). Needs the tiny fixture with its
picture (make mimo-tiny-generate)."""
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mimo_serve_fixture as fixture  # noqa: E402
from test_mimo_prefix_serve import Client  # noqa: E402


def end(client):
    """the final frame's fields of whatever request is answered next"""
    while True:
        line = client.p.stdout.readline()
        if not line:
            raise RuntimeError("engine closed:\n" + "".join(client._err)[-2000:])
        fields = line.decode("latin-1").split()
        if fields and fields[0] in ("DATA", "ECHO"):
            client.p.stdout.read(int(fields[2]) + 1)
        elif fields and fields[0] in ("DONE", "ERROR"):
            return fields


@unittest.skipUnless(fixture.available() and fixture.has_vision(), "needs the tiny MiMo fixture with its picture")
class RefusedSubmitDropsItsImage(unittest.TestCase):
    def run_case(self, slots, refuse):
        c = Client(log_prefix=False, KV_SLOTS=str(slots))
        try:
            c.image("1")
            refuse(c)
            self.assertEqual(end(c)[:2], ["ERROR", "1"])
            out = c.submit("2", "plain text, no picture", max_tokens=2, ext="")
            self.assertEqual(out["end"][0], "DONE", " ".join(out["end"]))
        finally:
            c.close()

    def bad_slot(self, c):
        data = b"text"
        c.p.stdin.write(b"SUBMIT 1 9 %d 2 0 1\n" % len(data) + data + b"\n")
        c.p.stdin.flush()

    def bad_header(self, c):
        c.p.stdin.write(b"SUBMIT 1 0 4 two 0 1\ntext\n")
        c.p.stdin.flush()

    def test_single_slot(self):
        for refuse in (self.bad_slot, self.bad_header):
            with self.subTest(refuse.__name__):
                self.run_case(1, refuse)

    def test_mux(self):
        for refuse in (self.bad_slot, self.bad_header):
            with self.subTest(refuse.__name__):
                self.run_case(2, refuse)



@unittest.skipUnless(fixture.available() and fixture.has_vision(), "needs the tiny MiMo fixture with its picture")
class CliRefusesAnOddGrid(unittest.TestCase):
    def test_odd_grid(self):
        # #3487: vision_run merges 2x2 patches and gave NULL for an odd side; the CLI then prefilled
        # the pads as plain embeddings and printed tokens with exit 0
        _payload, grid_h, grid_w, pads = fixture.image_payload()
        config = __import__("json").loads((fixture.FIXTURE / "config.json").read_text())
        ids = " ".join([str(config["image_token_id"])] * pads)
        for grid in ((grid_h + 1, grid_w), (grid_h, 1)):
            with self.subTest(grid=grid):
                r = subprocess.run([str(fixture.ENGINE), str(fixture.FIXTURE), "--ids", ids, "--ngen", "1",
                                    "--image", str(fixture.FIXTURE / "patches.f32"), "--grid", *map(str, grid)],
                                   env=dict(__import__("os").environ, OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1"),
                                   capture_output=True, text=True, timeout=300)
                self.assertEqual(r.returncode, 2, r.stderr[-800:])
                self.assertIn("--grid", r.stderr)


if __name__ == "__main__":
    unittest.main()
