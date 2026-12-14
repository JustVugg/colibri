#!/usr/bin/env python3
"""#3423: a K3 prompt past 65536 tokens on the tiny fixture.

The serve read the prompt into a fixed buffer of 65536 ids: a chat that encoded to more
ended the engine (`chat prompt too long`, exit 1, the requests queued behind it lost),
and a longer plain prompt with K3_MAXT above 65536 was cut to its first 65536 tokens
and run as if that were all of it. Now:
  - a chat past the context is answered CONTEXT_EXCEEDED and the engine serves the next
    request;
  - a plain prompt is read whole up to K3_MAXT: ACCEPT counts more than 65536 tokens.

The derived fixture (config, weights, tests/tok_kimi_tiny.json) as kimi_k3_park_harness.py builds it.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def frames(process, request_id):
    """the request's frames up to its end (DONE or ERROR), as (name, fields, data)"""
    out = []
    while True:
        line = process.stdout.readline()
        if not line:
            raise AssertionError(f"the engine closed stdout during {request_id} "
                                 f"(exit {process.poll()})")
        fields = line.decode("utf-8", "replace").split()
        if not fields or len(fields) < 2 or fields[1] != request_id:
            continue
        if fields[0] == "DATA":
            process.stdout.read(int(fields[2]) + 1)
        out.append(fields)
        if fields[0] in ("DONE", "ERROR"):
            return out
        if fields[0] == "ACCEPT" and request_id.startswith("cut"):
            process.stdin.write(f"CANCEL {request_id}\n".encode()); process.stdin.flush()


def submit(process, request_id, payload, max_tokens=2):
    data = payload.encode("utf-8")
    process.stdin.write(f"SUBMIT {request_id} 0 {len(data)} {max_tokens} 0.0 1.0\n".encode() + data + b"\n")
    process.stdin.flush()
    return frames(process, request_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--tokenizer", default=str(Path(__file__).parent / "tok_kimi_tiny.json"))
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="kimi-k3-long-"))
    try:
        model = work / "fixture"
        model.mkdir()
        shutil.copy(Path(args.fixture) / "config.json", model / "config.json")
        shutil.copy(Path(args.fixture) / "model.safetensors", model / "model.safetensors")
        shutil.copy(args.tokenizer, model / "tokenizer.json")
        for maxt, check in (("8192", "chat"), ("200000", "plain")):
            env = dict(os.environ, SERVE="1", SNAP=str(model), K3_MAXT=maxt)
            with open(work / "stderr", "wb") as log:
                process = subprocess.Popen([args.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=log, env=env)
                try:
                    if check == "chat":
                        text = "alpha beta gamma " * 18000   # 306000 bytes
                        chat = f"K3CHAT1\nM user {len(text.encode())}\n{text}G 0\n"
                        got = submit(process, "long", chat)
                        if got[-1][0] != "ERROR" or "CONTEXT_EXCEEDED" not in " ".join(got[-1]):
                            raise AssertionError(f"a chat past the context: {got[-1]}")
                        after = submit(process, "next", "alpha beta")
                        if after[-1][0] != "DONE":
                            raise AssertionError(f"the request after it: {after[-1]}")
                        print("ok chat: CONTEXT_EXCEEDED, and the engine answered the next request")
                    else:
                        # about 100,000 tokens: past the old buffer, inside K3_MAXT
                        got = submit(process, "cut", "alpha beta gamma " * 11000)
                        accept = [f for f in got if f[0] == "ACCEPT"]
                        if not accept:
                            raise AssertionError(f"a plain prompt inside K3_MAXT: {got[-1]}")
                        n = int(accept[0][2])
                        if n <= 65536:
                            raise AssertionError(f"the plain prompt was cut: ACCEPT {n}")
                        print(f"ok plain: ACCEPT {n} tokens, the whole prompt")
                finally:
                    process.stdin.close()
                    process.wait(timeout=120)
        print("kimi-k3-long-prompt: all checks passed")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
