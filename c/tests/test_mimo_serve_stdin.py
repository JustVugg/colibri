"""#3424: MiMo with KV_SLOTS > 1 went into its mux before coli_serve_stdio_init(), so stdin
stayed buffered by stdio: a CANCEL written with its SUBMIT in one write() sat in the FILE
buffer, unseen by coli_serve_stdin_ready(), until the turn ended."""
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mimo_serve_fixture as fx  # noqa: E402


@unittest.skipUnless(fx.available(), "needs the mimo engine and make mimo-tiny-generate")
class CancelInTheSameWrite(unittest.TestCase):
    def test_a_cancel_written_with_its_submit_ends_the_request(self):
        env = dict(os.environ, **fx.engine_env(KV_SLOTS="2"))
        process = subprocess.Popen([str(fx.ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, env=env)
        try:
            prompt = b"hello there"
            process.stdin.write(b"SUBMIT a 0 %d 200 0.0 1.0\n" % len(prompt) + prompt + b"\nCANCEL a\n")
            process.stdin.flush()
            started, last = time.monotonic(), None
            while True:
                line = process.stdout.readline()
                self.assertTrue(line, "the engine closed stdout")
                fields = line.decode("utf-8", "replace").split()
                if len(fields) >= 3 and fields[0] == "DATA" and fields[1] == "a":
                    process.stdout.read(int(fields[2]) + 1)
                if len(fields) >= 2 and fields[1] == "a" and fields[0] in ("DONE", "ERROR"):
                    last = fields
                    break
            self.assertEqual(last[:3], ["ERROR", "a", "CANCELLED"], f"after {time.monotonic() - started:.2f} s")
        finally:
            process.stdin.close()
            process.wait(timeout=60)


if __name__ == "__main__":
    unittest.main()
