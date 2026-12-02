"""CPU-only token-budget oracle against observed native ACCEPT/error counts."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import time
from run_serving import OUT, atomic, fingerprint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT / "token-budget-qualification.json")
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Preserve prior qualification: supply a new --output receipt path")
    root = OUT.parents[2]
    home = Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"
    cc = home / "dory-tools/winlibs/mingw64/bin/gcc.exe"
    private = Path(tempfile.mkdtemp(prefix="cascade-token-budget-", dir=home))
    exe = private / "token-budget.exe"
    flags = ["-D_FILE_OFFSET_BITS=64", "-O0", "-ffunction-sections", "-fdata-sections",
             "-Wl,--gc-sections", "-Wno-unknown-pragmas"]
    source = root / "c/tools/cascade/token_budget.c"
    start = time.perf_counter()
    built = subprocess.run([str(cc), *flags, str(source), "-o", str(exe), "-lm", "-lpsapi", "-static"],
                           capture_output=True, timeout=120)
    (private / "build.log").write_bytes(built.stdout + built.stderr)
    if built.returncode:
        print(built.stderr.decode(errors="replace")[-6000:])
        raise RuntimeError("token-only build failed")
    tokenizer = Path(os.environ["LOCALAPPDATA"]) / "Colibri/models/qwen35-9b-q6/tokenizer.json"
    result = {"scope": "CPU-only native raw-prompt tokenizer preflight, registered JSON route only",
              "flags": flags, "executable_sha256": fingerprint(exe),
              "tool_source_sha256": fingerprint(source),
              "qwen_source_sha256": fingerprint(root / "c/qwen36.c"),
              "tokenizer_sha256": fingerprint(tokenizer), "gpu_jobs": 0, "model_loads": 0,
              "cases": [], "build_seconds": time.perf_counter() - start}
    pilot = json.loads((OUT / "serving-prompts.json").read_text())
    held = json.loads((OUT / "heldout-prompts.json").read_text())
    cases = [("pilot_short", pilot["short"], 51), ("pilot_long", pilot["long"], 1437),
             ("heldout_mid", held["heldout_mid"], 263), ("heldout_long", held["heldout_long"], 2083)]
    for name, text, expected in cases:
        path = private / (name + ".txt")
        path.write_bytes(text.encode())
        t = time.perf_counter()
        p = subprocess.run([str(exe), str(tokenizer), str(path), "2048", "32"],
                           capture_output=True, timeout=20)
        measured = json.loads(p.stdout)
        assert measured["native_prompt_tokens"] == expected
        assert measured["fits"] == (expected + 32 <= 2048)
        assert p.returncode == (0 if measured["fits"] else 4)
        result["cases"].append({"name": name, "reference": "observed native ACCEPT/CONTEXT_EXCEEDED",
                                "expected_tokens": expected, "result": measured,
                                "exit_code": p.returncode, "wall_s": time.perf_counter() - t})
    result["passed"] = True
    result["private_executable"] = str(exe)
    result["total_wall_s"] = time.perf_counter() - start
    atomic(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
