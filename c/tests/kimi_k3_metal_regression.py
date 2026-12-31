#!/usr/bin/env python3
"""Metal regression for Kimi K3 and K3.1 tiny fixtures (issue #3629).

Runs the full suite with K3_METAL=1 (the Make target also runs the existing
checkpoint, park, prefix-store and oracle harnesses) and adds explicit checks
for:
  * CPU vs Metal numerical identity on both fixtures;
  * reset behavior: a divergent request with parking/checkpointing disabled
    resets the host KDA state; the next answer must equal a cold engine;
  * copy-mode and zero-copy persistent Metal wrappers (direct backend test in
    tests/test_metal_kda_wrapper.mm, run by the Make target).

The reset check reproduced the original defect on unmodified dev (copy-mode
buffers kept the pre-reset GPU state) and passes with the copy-mode refresh.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_kimi_k3_ckpt import Serve  # noqa: E402

EXACT_ENV = {
    "K3_BITS": "32",
    "K3_MLA_BITS": "32",
    "K3_HEAD_BITS": "32",
    "K3_IDOT": "0",
    "COLI_TEMP": "0",
}
PROMPT_IDS = [5, 7, 9, 11, 13, 17, 19, 23, 29, 31, 37, 41]


def run_ids(binary, fixture, metal):
    env = dict(os.environ, **EXACT_ENV)
    env["K3_METAL"] = "1" if metal else "0"
    result = subprocess.run(
        [str(binary), str(fixture), "--ids", " ".join(map(str, PROMPT_IDS)),
         "--ngen", "6"],
        env=env, capture_output=True, text=True, timeout=300,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"{fixture.name} K3_METAL={int(metal)} exited {result.returncode}:\n"
            f"{result.stderr[-2000:]}")
    tokens = [int(t) for t in result.stdout.split("TUNE")[0].split()]
    if metal and "[K3-METAL] init OK" not in result.stderr:
        raise AssertionError(
            "K3_METAL=1 did not initialize the Metal backend:\n"
            + result.stderr[-2000:])
    return tokens, result.stderr


def make_model(fixture, tokenizer, parent):
    model = parent / "fixture"
    model.mkdir()
    shutil.copy(fixture / "config.json", model / "config.json")
    shutil.copy(fixture / "model.safetensors", model / "model.safetensors")
    shutil.copy(tokenizer, model / "tokenizer.json")
    return model


def reset_check(binary, fixture, tokenizer, label):
    work = Path(tempfile.mkdtemp(prefix="kimi-k3-metal-reset-"))
    try:
        model = make_model(fixture, tokenizer, work)
        env = {"K3_METAL": "1", "COLI_PARK": "0", "COLI_KV_PREFIX": "0"}
        prompt1 = "Alpha beta gamma delta epsilon zeta.\nQuestion about apples?\n"
        prompt2 = "Different prompt about mountain rivers and bridges.\n"
        serve = Serve(binary, model, env, work / "session.stderr")
        try:
            a = serve.submit(prompt1, 6)
            b = serve.submit(prompt2, 6)
        finally:
            serve.close()
        log = (work / "session.stderr").read_text(errors="replace")
        if "[K3-METAL] init OK" not in log:
            raise AssertionError(f"{label}: Metal did not initialize:\n{log[-2000:]}")
        cold_a = Serve(binary, model, env, work / "cold-a.stderr")
        try:
            want_a = cold_a.submit(prompt1, 6)
        finally:
            cold_a.close()
        cold_b = Serve(binary, model, env, work / "cold-b.stderr")
        try:
            want_b = cold_b.submit(prompt2, 6)
        finally:
            cold_b.close()
        if a[0] != want_a[0]:
            raise AssertionError(
                f"{label}: first request differs from cold: {a[0]!r} vs {want_a[0]!r}")
        if b[0] != want_b[0]:
            raise AssertionError(
                f"{label}: post-reset request differs from cold engine: "
                f"{b[0]!r} vs {want_b[0]!r}")
        print(f"ok {label} Metal reset: post-reset answer equals cold engine")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--k3", required=True, type=Path)
    parser.add_argument("--k31", required=True, type=Path)
    parser.add_argument("--tokenizer",
                        default=str(Path(__file__).parent / "tok_kimi_tiny.json"))
    args = parser.parse_args()
    binary = args.binary.resolve()
    tokenizer = Path(args.tokenizer).resolve()
    fixtures = [("K3", args.k3.resolve()), ("K3.1", args.k31.resolve())]
    for label, fixture in fixtures:
        cpu, _ = run_ids(binary, fixture, metal=False)
        gpu, _ = run_ids(binary, fixture, metal=True)
        if cpu != gpu:
            raise AssertionError(
                f"{label}: CPU and Metal tokens differ: {cpu} vs {gpu}")
        print(f"ok {label} CPU vs Metal numerical identity: {len(gpu)} tokens equal")
        reset_check(binary, fixture, tokenizer, label)
    print("kimi-k3-metal-regression: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
