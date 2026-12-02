"""Build exact retained sampler oracles and optionally the private native host."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile
from prepare_retained import normalize_header

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/experiments/cascade"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cc", default="gcc")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise RuntimeError("Refusing to replace retained qualification evidence")
    plan = json.loads((OUT / "retained-plan.json").read_text())
    normalized = normalize_header((ROOT / "c/qwen36_sample.h").read_text())
    assert hashlib.sha256(normalized.encode()).hexdigest() == plan["source_identity"]["normalized_header_sha256"]
    began = time.perf_counter()
    home = Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode" if os.name == "nt" else Path(tempfile.gettempdir())
    private = Path(tempfile.mkdtemp(prefix="cascade-retained-", dir=home))
    env = dict(os.environ)
    if Path(args.cc).is_absolute():
        env["PATH"] = str(Path(args.cc).parent) + os.pathsep + env["PATH"]
    env.pop("COLI_LOGIT_DUMP", None)
    env.pop("DORY_CPU_SAMPLE_RADIX", None)
    old = json.loads((OUT / "serving-build.json").read_text())
    flags = old["flags"] if os.name == "nt" else ["-std=gnu11", "-O3", "-fno-fast-math", "-ffp-contract=off"]
    link = old["link_flags"] if os.name == "nt" else ["-lm"]
    report = {"id": plan["id"], "phase": "retained_source_build_and_CPU_gates",
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
              "source_header_normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
              "flags": flags, "link_flags": link, "runs": [], "steps": [],
              "private_directory": str(private), "complete": False,
              "gpu_jobs": 0, "installed_changes": False}

    def step(command, name, test_env=env):
        start = time.perf_counter()
        result = subprocess.run([str(x) for x in command], env=test_env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        (private / (name + ".log")).write_bytes(result.stdout)
        report["steps"].append({"name": name, "command": [str(x) for x in command],
                                 "exit_code": result.returncode, "wall_s": time.perf_counter()-start,
                                 "output_sha256": hashlib.sha256(result.stdout).hexdigest()})
        print(f"{name}: exit={result.returncode} wall={time.perf_counter()-start:.3f}s", flush=True)
        if result.returncode:
            print(result.stdout.decode(errors="replace")[-6000:])
            raise RuntimeError(name)
        return result.stdout.decode(errors="replace")

    try:
        for name in ("test_qwen36_sample", "test_qwen36_sample_radix"):
            binary = private / (name + (".exe" if os.name == "nt" else ""))
            step([args.cc, *flags, ROOT / "c/tests" / (name + ".c"), "-o", binary, *link], name + "-build")
            for selector in (None, "1", "other"):
                e = dict(env)
                if selector is not None:
                    e["DORY_CPU_SAMPLE_RADIX"] = selector
                command = [binary]
                if name.endswith("_radix"):
                    command.append("radix" if selector == "1" else "qsort")
                output = step(command, name + "-" + str(selector), e)
                report["runs"].append({"fixture": name, "selector": selector, "output": output.strip(),
                                       "executable_sha256": digest(binary)})
        if not args.cpu_only:
            assert os.name == "nt"
            raw = subprocess.check_output(["git", "archive", "--format=zip", "HEAD", "c"], cwd=ROOT)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                archive.extractall(private)
            c = private / "c"
            actual = normalize_header((c / "qwen36_sample.h").read_text())
            assert actual == normalized, "commit archive is stale relative to qualified working header"
            exe = c / "retained.exe"
            step([args.cc, *flags, *[c / x for x in ("qwen36.c", "qwen36_tier.c", "backend_loader.c", "cu_tier.c")],
                  "-o", exe, *link], "retained-host-build")
            reference = Path(old["private_directory"]) / "c"
            for name in old["artifacts"]:
                if name.endswith(".dll"):
                    assert digest(reference / name) == old["artifacts"][name]["sha256"]
                    shutil.copy2(reference / name, c / name)
                    assert digest(c / name) == old["artifacts"][name]["sha256"]
            report["artifacts"] = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
                                   for p in c.iterdir() if p.suffix == ".dll" or p.name == "retained.exe"}
            report["backend_provenance"] = old["backend_provenance"]
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["wall_s"] = time.perf_counter()-began
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"complete": report["complete"], "CPU_runs": len(report["runs"]),
                          "wall_s": report["wall_s"], "error": report.get("error")}), flush=True)


if __name__ == "__main__":
    main()
