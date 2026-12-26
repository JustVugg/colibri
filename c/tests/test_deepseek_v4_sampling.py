#!/usr/bin/env python3
"""Temperature and top_p sampling on the DeepSeek V4 serve path (#3229)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BINARY = HERE / ("deepseek_v4.exe" if sys.platform == "win32" else "deepseek_v4")
MODEL = HERE / "deepseek_v4_tiny"


def token_prompt(ids: list[int]) -> str:
    return "".join(f"<t{token:03d}>" for token in ids)


class V4Serve:
    def __init__(self, extra: dict[str, str] | None = None) -> None:
        env = dict(os.environ, SERVE="1", SNAP=str(MODEL), CTX="128",
                   COLI_VULKAN="0", COLI_CUDA="0", OMP_NUM_THREADS="2",
                   **(extra or {}))
        self.p = subprocess.Popen(
            [str(BINARY)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env,
        )
        self.n = 0
        assert self.p.stdout is not None
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError(f"engine exited before READY: {self.close()}")
            if b"READY" in line:
                break

    def submit(self, prompt: str, max_tokens: int,
               temperature: float = 0.0, top_p: float = 1.0,
               slot: int = 0) -> str:
        self.n += 1
        rid = f"r{self.n}"
        payload = prompt.encode("utf-8")
        header = (f"SUBMIT {rid} {slot} {len(payload)} {max_tokens} "
                  f"{temperature} {top_p} 0\n").encode("ascii")
        assert self.p.stdin is not None and self.p.stdout is not None
        self.p.stdin.write(header + payload + b"\n")
        self.p.stdin.flush()
        pieces: list[bytes] = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise AssertionError(f"engine closed stdout during {rid}: {self.close()}")
            fields = line.decode("utf-8", "replace").split()
            if not fields:
                continue
            if fields[0] == "ERROR":
                raise AssertionError(f"engine ERROR: {line!r}")
            if fields[0] == "DATA" and len(fields) == 3:
                pieces.append(self.p.stdout.read(int(fields[2])))
                self.p.stdout.read(1)
            elif fields[0] == "DONE":
                break
        return b"".join(pieces).decode("utf-8", "replace")

    def close(self) -> str:
        err = ""
        try:
            if self.p.stdin:
                self.p.stdin.close()
            if self.p.stderr:
                err = self.p.stderr.read().decode("utf-8", "replace")
                self.p.stderr.close()
            if self.p.stdout:
                self.p.stdout.close()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        return err


@unittest.skipUnless(BINARY.exists(), "deepseek_v4 binary not built")
@unittest.skipUnless((MODEL / "ref.json").exists() and any(MODEL.glob("*.safetensors")),
                     "deepseek_v4_tiny safetensors fixture absent")
class DeepSeekV4SamplingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ref = json.loads((MODEL / "ref.json").read_text(encoding="utf-8"))
        cls.prompt = token_prompt(ref["cases"]["short"]["prompt_ids"])

    def test_temperature_and_top_p_sampling(self) -> None:
        # Greedy baseline (temperature=0).
        s0 = V4Serve({"SEED": "1"})
        greedy = s0.submit(self.prompt, max_tokens=12, temperature=0.0, top_p=1.0)
        err0 = s0.close()
        self.assertNotIn("ignored; target engine is greedy", err0)

        # Deterministic with fixed SEED and temperature > 0.
        s1 = V4Serve({"SEED": "42"})
        out_seed42_a = s1.submit(self.prompt, max_tokens=12, temperature=1.5, top_p=0.95)
        err1 = s1.close()
        self.assertNotIn("ignored; target engine is greedy", err1)

        s2 = V4Serve({"SEED": "42"})
        out_seed42_b = s2.submit(self.prompt, max_tokens=12, temperature=1.5, top_p=0.95)
        s2.close()
        self.assertEqual(out_seed42_a, out_seed42_b)

        # High temperature across several seeds must diverge from greedy.
        samples = {out_seed42_a}
        for seed in ("7", "19", "101", "2026"):
            s = V4Serve({"SEED": seed})
            samples.add(s.submit(self.prompt, max_tokens=12, temperature=1.5, top_p=0.95))
            s.close()
        self.assertTrue(any(out != greedy for out in samples),
                        f"all high-temperature draws matched greedy: {greedy!r}")

        # Tiny top_p collapses the nucleus to the top-1 token, matching greedy.
        s3 = V4Serve({"SEED": "42"})
        out_top1 = s3.submit(self.prompt, max_tokens=12, temperature=1.5, top_p=1e-6)
        s3.close()
        self.assertEqual(out_top1, greedy)

    def test_speculative_sampling(self) -> None:
        s0 = V4Serve({"SEED": "1", "V4_DRAFT": "4"})
        greedy = s0.submit(self.prompt, max_tokens=12, temperature=0.0, top_p=1.0)
        s0.close()

        # Tiny top_p under speculative decoding must still match greedy.
        s1 = V4Serve({"SEED": "42", "V4_DRAFT": "4"})
        out_top1 = s1.submit(self.prompt, max_tokens=12, temperature=1.5, top_p=1e-6)
        s1.close()
        self.assertEqual(out_top1, greedy)

        # High temperature under speculative decoding diverges from greedy.
        samples = set()
        for seed in ("7", "42", "101", "2026"):
            s = V4Serve({"SEED": seed, "V4_DRAFT": "4"})
            samples.add(s.submit(self.prompt, max_tokens=12, temperature=1.5, top_p=0.95))
            s.close()
        self.assertTrue(any(out != greedy for out in samples))

    def test_mux_sampling(self) -> None:
        s0 = V4Serve({"SEED": "1", "KV_SLOTS": "2"})
        greedy = s0.submit(self.prompt, max_tokens=10, temperature=0.0, top_p=1.0, slot=0)
        s0.close()

        s1 = V4Serve({"SEED": "42", "KV_SLOTS": "2"})
        out_top1 = s1.submit(self.prompt, max_tokens=10, temperature=1.5, top_p=1e-6, slot=0)
        s1.close()
        self.assertEqual(out_top1, greedy)

        samples = set()
        for seed in ("7", "42", "101", "2026"):
            s = V4Serve({"SEED": seed, "KV_SLOTS": "2"})
            samples.add(s.submit(self.prompt, max_tokens=10, temperature=1.5, top_p=0.95, slot=0))
            s.close()
        self.assertTrue(any(out != greedy for out in samples))


if __name__ == "__main__":
    unittest.main()
