"""Cheap native-token budget check for the qualified registered JSON route."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from run_serving import OUT, fingerprint
from run_serving import atomic


def check_budgets(prompts, tokenizer, capacity=2048, generation=32, qualification=None):
    record = json.loads((qualification or OUT / "token-budget-qualification.json").read_text())
    exe = Path(record["private_executable"])
    if not record["passed"] or fingerprint(exe) != record["executable_sha256"]:
        raise RuntimeError("Token preflight binary is absent/stale; requalify before model launch")
    if fingerprint(tokenizer) != record["tokenizer_sha256"]:
        raise RuntimeError("Tokenizer differs from preflight qualification; do not infer compatibility")
    if fingerprint(OUT.parents[2] / "c/qwen36.c") != record["qwen_source_sha256"]:
        raise RuntimeError("Native tokenizer source changed; requalify preflight")
    home = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp/opencode"
    started = time.perf_counter()
    result = {"scope": record["scope"], "gpu_jobs": 0, "model_loads": 0,
              "prompts": {}, "fits_all": True}
    with tempfile.TemporaryDirectory(prefix="cascade-token-preflight-", dir=home) as private:
        for index, (name, text) in enumerate(prompts.items()):
            path = Path(private) / f"prompt-{index}.txt"
            path.write_bytes(text.encode())
            p = subprocess.run([str(exe), str(tokenizer), str(path), str(capacity), str(generation)],
                               capture_output=True, timeout=20)
            if p.returncode not in (0, 4):
                raise RuntimeError(f"Native token preflight failed, exit={p.returncode}; no model launch")
            measured = json.loads(p.stdout)
            if p.returncode != (0 if measured["fits"] else 4):
                raise RuntimeError("Contradictory native preflight exit/result")
            measured["prompt_utf8_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            result["prompts"][name] = measured
            result["fits_all"] &= measured["fits"]
    result["wall_s"] = time.perf_counter() - started
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CPU-only preflight; exit4 means capacity denied, no model launch")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Refusing to overwrite a preflight receipt")
    result = check_budgets(json.loads(args.prompts.read_text()), args.tokenizer, qualification=args.qualification)
    atomic(args.output, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["fits_all"] else 4)
