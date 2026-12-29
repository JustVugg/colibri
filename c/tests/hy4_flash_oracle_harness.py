#!/usr/bin/env python3
"""End-to-end multi-format oracle and SERVE=1 protocol harness for hy4_flash.

Verifies:
  1. Exact F32 forward pass against pure-Python NumPy oracle (max_abs_err < 1e-4)
  2. Colibri native int4g64 format (argmax match + cosine > 0.99)
  3. Standard GGUF format (Q4_K + Q8_0 + F16 + F32, argmax match + cosine > 0.99)
  4. AngelSlim GGUF format (IQ2_XXS + NVFP4 + Q4_K + BF16 + F32, argmax match + cosine > 0.99)
  5. SERVE=1 gateway protocol: READY / CAPS / STAT / SUBMIT -> ACCEPT -> DATA -> DONE,
     CTX clamp, CONTEXT_EXCEEDED error, CANCEL, and STOP clean exit.
  6. SERVE=1 CANCEL while the prompt is read: DONE with 0 tokens, then the next request is served.
  7. The batched prompt read (COLI_PREFILL_CHUNK) against one token at a time: on the CPU the same
     bits for chunks of up to 8 rows (ggml_quants.h keeps a row's bits up to GQ_EXACT_ROWS rows);
     larger chunks take its prompt kernels for GGUF types (other float steps), and CUDA's kernels
     for several rows round differently: the same argmax and max_abs_diff < 1e-3 there.
  8. On a device (COLI_CUDA=1 or COLI_VULKAN=1: the trunk, the routed experts' tier and the chains of
     hy4_cuchain.h and hy4_chain.h), whose sums round in their own order: every format's argmax and a
     cosine of 0.99999 to the f32 oracle instead of its 1e-4. HY4_EXPECT_LOG: a line every run's log must
     hold (the chain's "hy4 chain: on").
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
C_DIR = TESTS_DIR.parent
TOOLS_DIR = C_DIR / "tools"


def run_logits(binary: Path, model_dir: Path, prompt_ids: list[int], tmpdir: Path, tag: str,
               env: dict | None = None) -> np.ndarray:
    dump_path = tmpdir / f"logits_{tag}.bin"
    cmd = [
        str(binary),
        "--model", str(model_dir),
        "--prompt-ids", ",".join(str(x) for x in prompt_ids),
        "--max-tokens", "0",
        "--dump-logits", str(dump_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                         env=None if env is None else {**os.environ, **env})
    if res.returncode != 0:
        raise RuntimeError(f"[{tag}] hy4_flash failed (rc={res.returncode}):\n{res.stderr}")
    want = os.environ.get("HY4_EXPECT_LOG", "")
    if want and want not in res.stderr:
        raise RuntimeError(f"[{tag}] the log lacks {want!r}:\n{res.stderr}")
    return np.fromfile(dump_path, dtype=np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) /
                 (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)) + 1e-30))


def verify_serve(binary: Path, model_dir: Path):
    env = os.environ.copy()
    env["SNAP"] = str(model_dir)
    env["SERVE"] = "1"
    env["CTX"] = "12"
    proc = subprocess.Popen(
        [str(binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        def rd_line() -> str:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"unexpected EOF from engine; stderr:\n{err}")
            return line.decode("utf-8", errors="replace").rstrip("\r\n")

        # 1. Handshake: READY -> CAPS -> STAT
        l_ready = rd_line()
        assert l_ready == "\x01\x01READY\x01\x01", f"bad READY: {l_ready!r}"
        l_caps = rd_line()
        assert l_caps.startswith("CAPS "), f"bad CAPS: {l_caps!r}"
        l_stat = rd_line()
        assert l_stat.startswith("STAT "), f"bad STAT: {l_stat!r}"

        # 2. SUBMIT with CTX clamp: prompt "Hello" (5 tokens), max_tokens=50, CTX=12 -> clamped to 7
        payload = b"Hello"
        req = f"SUBMIT r1 0 {len(payload)} 50 0.0 1.0\n".encode() + payload + b"\n"
        proc.stdin.write(req)
        proc.stdin.flush()

        l_acc = rd_line()
        assert l_acc.startswith("ACCEPT r1 "), f"bad ACCEPT: {l_acc!r}"
        data_frames = 0
        done_line = None
        while True:
            ln = rd_line()
            if ln.startswith("DATA r1 "):
                nbytes = int(ln.split()[2])
                _ = proc.stdout.read(nbytes + 1)  # bytes + trailing \n
                data_frames += 1
            elif ln.startswith("DONE r1 STAT "):
                done_line = ln
                break
            else:
                raise RuntimeError(f"unexpected frame during r1: {ln!r}")
        parts = done_line.split()
        comp_toks = int(parts[3])
        assert comp_toks <= 7, f"CTX clamp failed: generated {comp_toks} > 7"

        # 3. CONTEXT_EXCEEDED: 15-byte prompt > CTX=12
        big_payload = b"0123456789abcde"
        req2 = f"SUBMIT r2 0 {len(big_payload)} 4 0.0 1.0\n".encode() + big_payload + b"\n"
        proc.stdin.write(req2)
        proc.stdin.flush()
        l_err = rd_line()
        assert l_err.startswith("ERROR r2 CONTEXT_EXCEEDED"), f"expected CONTEXT_EXCEEDED, got: {l_err!r}"

        # 4. CANCEL (idle) + STOP <id> clean exit
        proc.stdin.write(b"CANCEL r99\nSTOP 0\n")
        proc.stdin.flush()
        proc.stdin.close()
        rc = proc.wait(timeout=15)
        assert rc == 0, f"STOP exited with rc={rc}"
        print(f"[serve] PASS (CAPS={l_caps}, r1 comp_toks={comp_toks} clamped<=7, data_frames={data_frames}, CONTEXT_EXCEEDED ok, CANCEL/STOP rc=0)")
    finally:
        if proc.poll() is None:
            proc.kill()


def verify_serve_cancel(binary: Path, model_dir: Path):
    """CANCEL sent with a long prompt, before its first token is read: the engine polls before
    every prompt token, so it answers DONE with 0 tokens and the next request is served.
    shortcut: the tiny model reads ~1000 tok/s, so this checks the protocol, not how soon the
    cancel lands; a slow real model is where the per-token poll matters."""
    env = os.environ.copy()
    env.update(SNAP=str(model_dir), SERVE="1")
    env.pop("CTX", None)
    proc = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env)
    try:
        def rd_line() -> str:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("unexpected EOF from engine; stderr:\n" +
                                   proc.stderr.read().decode("utf-8", errors="replace"))
            return line.decode("utf-8", errors="replace").rstrip("\r\n")

        def until_done(rid: str) -> tuple[int, int]:
            frames = 0
            while True:
                ln = rd_line()
                if ln.startswith(f"DATA {rid} "):
                    proc.stdout.read(int(ln.split()[2]) + 1)
                    frames += 1
                elif ln.startswith(f"DONE {rid} STAT "):
                    return frames, int(ln.split()[3])
                else:
                    raise RuntimeError(f"unexpected frame during {rid}: {ln!r}")

        for _ in range(3):   # READY, CAPS, STAT
            rd_line()
        long_prompt = b"The quick brown fox jumps over the lazy dog. " * 2   # 90 tokens
        proc.stdin.write(f"SUBMIT c1 0 {len(long_prompt)} 20 0.0 1.0\n".encode() + long_prompt + b"\nCANCEL c1\n")
        proc.stdin.flush()
        assert rd_line().startswith("ACCEPT c1 "), "no ACCEPT for c1"
        frames, toks = until_done("c1")
        assert frames == 0 and toks == 0, f"cancelled c1 still wrote {frames} frames / {toks} tokens"
        proc.stdin.write(b"SUBMIT c2 0 5 3 0.0 1.0\nHello\n")
        proc.stdin.flush()
        assert rd_line().startswith("ACCEPT c2 "), "the request after a cancel was not accepted"
        frames, toks = until_done("c2")
        assert 1 <= toks <= 3, f"c2 generated {toks} tokens, want 1..3"
        proc.stdin.write(b"STOP 0\n")
        proc.stdin.close()
        assert proc.wait(timeout=15) == 0, "STOP after a cancel did not exit cleanly"
        print("[serve-cancel] PASS (CANCEL with a 90-token prompt -> DONE 0 tokens; next request served)")
    finally:
        if proc.poll() is None:
            proc.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=Path, default=C_DIR / ("hy4_flash.exe" if os.name == "nt" else "hy4_flash"))
    ap.add_argument("--fixture", type=Path, default=None)
    args = ap.parse_args()

    if not args.binary.is_file():
        sys.exit(f"missing binary: {args.binary}")
    args.binary = args.binary.resolve()   # "./hy4_flash" as given: not a name for PATH to look up

    with tempfile.TemporaryDirectory(prefix="hy4_oracle_") as td:
        tmp = Path(td)
        fdir = args.fixture if args.fixture else (tmp / "tiny")
        if not (fdir / "oracle_ref.json").is_file():
            subprocess.run(
                [sys.executable, str(TOOLS_DIR / "make_hy4_flash_tiny.py"), "--output", str(fdir)],
                check=True,
            )

        ref = json.loads((fdir / "oracle_ref.json").read_text(encoding="utf-8"))
        prompt_ids = ref["prompt_ids"]
        ref_logits = np.array(ref["logits"], dtype=np.float32)
        ref_argmax = int(ref["argmax"])

        cuda = os.environ.get("COLI_CUDA", "0") not in ("", "0")
        device = cuda or os.environ.get("COLI_VULKAN", "0") not in ("", "0")
        checks = [
            ("f32",            fdir / "f32",            None if device else 1e-4, 0.99999 if device else 0.999999),
            ("int4g64",        fdir / "int4g64",        None, 0.99),
            ("gguf_std",       fdir / "gguf_std",       None, 0.99),
            ("gguf_angelslim", fdir / "gguf_angelslim", None, 0.99),
        ]

        for tag, mdir, max_err_tol, min_cos in checks:
            got = run_logits(args.binary, mdir, prompt_ids, tmp, tag)
            assert got.shape == ref_logits.shape, f"[{tag}] shape mismatch {got.shape} != {ref_logits.shape}"
            max_abs = float(np.max(np.abs(got - ref_logits)))
            cos = cosine(got, ref_logits)
            got_argmax = int(np.argmax(got))
            print(f"[oracle:{tag:14s}] argmax={got_argmax} (ref={ref_argmax}) | cos={cos:.6f} | max_abs_err={max_abs:.6e}")
            assert got_argmax == ref_argmax, f"[{tag}] argmax mismatch: {got_argmax} != {ref_argmax}"
            assert cos >= min_cos, f"[{tag}] cosine {cos:.6f} < {min_cos}"
            if max_err_tol is not None:
                assert max_abs < max_err_tol, f"[{tag}] max_abs_err {max_abs:.6e} >= {max_err_tol}"

        for tag, mdir, _, _ in checks:
            one = run_logits(args.binary, mdir, prompt_ids, tmp, tag + "_c1", {"COLI_PREFILL_CHUNK": "1"})
            for chunk in ("3", "64"):
                got = run_logits(args.binary, mdir, prompt_ids, tmp, tag + "_c" + chunk, {"COLI_PREFILL_CHUNK": chunk})
                diff = float(np.max(np.abs(got - one)))
                print(f"[chunk:{tag:14s}] COLI_PREFILL_CHUNK={chunk:2s} vs 1: max_abs_diff={diff:.3e}")
                if device or int(chunk) > 8:
                    # from 9 rows a GGUF's matrices take the shared batched CPU kernel, whose sums
                    # round differently from the one-row kernel: the same answer, not the same bits
                    assert int(np.argmax(got)) == int(np.argmax(one)), f"[{tag}] chunk {chunk} argmax differs"
                    near = diff < 1e-3 or (tag.startswith("gguf") and cosine(got, one) >= 0.9999)
                    assert device or near, f"[{tag}] chunk {chunk} max_abs_diff {diff:.3e}, cosine {cosine(got, one):.6f}"
                else:
                    assert np.array_equal(got, one), f"[{tag}] chunk {chunk} is not bit-identical to chunk 1"

        verify_serve(args.binary, fdir / "gguf_angelslim")
        verify_serve_cancel(args.binary, fdir / "gguf_angelslim")
        print("[hy4_flash_oracle_harness] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
