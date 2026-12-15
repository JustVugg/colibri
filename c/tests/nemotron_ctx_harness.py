#!/usr/bin/env python3
"""nemotron lowers a context above the checkpoint's max_position_embeddings instead of pre-allocating it.

The engine pre-allocates f32 KV for the whole context on the host (and on the card). Before the clamp a CTX far
above the model's length made xcalloc exit with "OOM allocating" before READY; the tiny fixture says 4096, so a
CTX of 2^30 must start, log the clamp and still answer a turn."""
import os
import subprocess
import sys
import tempfile


def main():
    binary = os.path.abspath(sys.argv[1])
    with tempfile.TemporaryDirectory() as td:
        fdir = os.path.join(td, "fix")
        subprocess.check_call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools",
                                                            "make_nemotron_tiny.py"), "--output", fdir, "--quant", "mixed"])
        env = dict(os.environ, SNAP=fdir, SERVE="1", COLI_NEMOTRON_CPU="1", CTX=str(1 << 30))
        prompt = b"hi"
        frames = b"SUBMIT r1 0 %d 3 0 1\n%s\n" % (len(prompt), prompt)
        p = subprocess.run([binary, "64"], input=frames, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=120)
        out, err = p.stdout.decode("ascii", "replace"), p.stderr.decode("ascii", "replace")
        assert p.returncode == 0, (p.returncode, err[-2000:])
        assert "context %d above max_position_embeddings 4096: using 4096" % (1 << 30) in err, err[-2000:]
        lines = out.splitlines()
        assert lines[0] == "\x01\x01READY\x01\x01", lines[:3]
        assert any(line.startswith("DONE r1 STAT 3 ") for line in lines), lines
    print("[PASS] ctx: CTX above max_position_embeddings is lowered to it with a log line, the engine starts and answers")


if __name__ == "__main__":
    main()
