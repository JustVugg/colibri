"""Private source-frozen Q36 host/backend build; never writes installed files."""
import argparse
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from run_screen import ROOT, generate_header, digest

OUT = ROOT / "docs/experiments/cascade"
HOME = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp/opencode"
GCC = HOME / "dory-tools/winlibs/mingw64/bin/gcc.exe"
CUDA = HOME / "dory-cuda/cuda"
MSVC = HOME / "dory-msvc"
BASE = "ab98f29f8acef3a48dc37838c3d896c9acc9b908"


WRAPPER = r'''
static unsigned long long cascade_calls, cascade_rng_calls;
static unsigned long long cascade_token_hash;
static double cascade_sample_seconds;
static int cascade_profile = -1;
static double cascade_clock(void) {
    LARGE_INTEGER q, f; QueryPerformanceCounter(&q); QueryPerformanceFrequency(&f);
    return (double)q.QuadPart / (double)f.QuadPart;
}
static int cascade_rand(void) { cascade_rng_calls++; return rand(); }
static void cascade_reset(void) {
    cascade_calls=cascade_rng_calls=0;
    cascade_token_hash=14695981039346656037ULL;
    cascade_sample_seconds=0.;
    if(cascade_profile<0) {
        const char *p=getenv("CASCADE_SAMPLE_PROFILE");
        cascade_profile=p && !strcmp(p,"1");
    }
}
'''

TAIL = r'''
static int serve_sample(const float *lo, int V, float temp, float top_p) {
    double t = cascade_profile ? cascade_clock() : 0.;
    int token = cascade_sample_impl(lo,V,temp,top_p);
    if(cascade_profile) cascade_sample_seconds += cascade_clock()-t;
    cascade_calls++;
    cascade_token_hash ^= (unsigned)token;
    cascade_token_hash *= 1099511628211ULL;
    return token;
}
'''


def instrument(header):
    text = header.replace("static int serve_sample(", "static int cascade_sample_impl(")
    text = text.replace("rand()", "cascade_rand()")
    # Append wrapper after the guard; this header is included once by qwen36.c.
    return WRAPPER + text + TAIL


def execute(command, cwd, env, log):
    begin = time.perf_counter()
    proc = subprocess.run([str(x) for x in command], cwd=cwd, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    log.write_bytes(proc.stdout)
    print(f"{log.name}: exit={proc.returncode} wall={time.perf_counter()-begin:.2f}s", flush=True)
    if proc.returncode:
        print(proc.stdout.decode(errors="replace")[-8000:])
        raise RuntimeError(f"build failed: {log}")
    return {"command": [str(x) for x in command], "wall_seconds": time.perf_counter()-begin,
            "log_sha256": digest(proc.stdout)}


def finish_backend(args, report, c, env, private, began):
    if args.retained_backend:
        source = args.retained_backend
        assert (source / "coli_cuda.dll").exists()
        copied = []
        for path in source.glob("*.dll"):
            if path.name == "coli_cuda.dll" or path.name.startswith(("cudart64_", "cublas")):
                before = digest(path.read_bytes())
                shutil.copy2(path, c / path.name)
                assert digest((c / path.name).read_bytes()) == before
                assert digest(path.read_bytes()) == before
                copied.append(path.name)
        report["backend_provenance"] = {
            "kind": "retained installed reference binary, copied read-only to private staging",
            "fresh_build_failure": "CUDA13 toolkit missing cuda_profiler_api.h; no kernel patch or new toolkit download",
            "source_revision_of_binary": None,
            "source_revision_note": "Unknown binary build revision; do not label it a fresh integration-base CUDA build",
            "same_backend_all_arms": True, "copied_files": copied}
    else:
        compile_backend(args, report, c, env, private)
    report["artifacts"] = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p.read_bytes())}
                           for p in c.iterdir() if p.name in ("original.exe", "candidate.exe", "coli_cuda.dll")
                           or p.name.startswith(("cudart64_", "cublas"))}
    report["compiler"] = subprocess.check_output([str(GCC), "--version"], env=env).decode().splitlines()[0]
    report["finalization_wall_seconds"] = time.perf_counter() - began
    report["total_build_seconds"] = None if args.resume else report["finalization_wall_seconds"]
    report["cost_note"] = "Resumed attempts retain private logs; total setup/developer wall is not inferred from finalization."
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"complete": True, "private_directory": str(private),
                      "artifacts": report["artifacts"]}, indent=2))


def compile_backend(args, report, c, env, private):
    nv_env = dict(env)
    # The reviewed setup is eight static SET lines; avoid cmd's quote rewriting.
    setup = MSVC / "setup_x64.cmd"
    for line in setup.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r'set "([^=]+)=(.*)"', line, re.I)
        if match:
            key, value = match.groups()
            nv_env[key] = value.replace("%PATH%", nv_env["PATH"])
    nvcc = CUDA / "bin/nvcc.exe"
    report["steps"].append(execute(
        [nvcc, "-O3", "-std=c++17", "-ftz=false", "-arch=sm_120",
         "-Xcompiler=/MD", "-shared", "-cudart", "shared", "-DCOLI_CUDA_BUILDING_DLL",
         "-L" + str(CUDA / "lib/x64"), "-lcudart",
         "backend_cuda.cu", "cuda_chain.cu", "cu_xb.cu", "backend_cuda_ink.cu",
         "-o", "coli_cuda.dll"], c, nv_env, private / "backend-build.log"))
    runtimes = list((CUDA / "bin").rglob("cudart64_*.dll"))
    assert runtimes
    for runtime in runtimes:
        shutil.copy2(runtime, c / runtime.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT / "serving-build.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--finish-backend", action="store_true")
    parser.add_argument("--retained-backend", type=Path,
                        help="Explicit read-only reference DLL directory, identical in all arms")
    args = parser.parse_args()
    approval = json.loads((OUT / "autonomous-approval.json").read_text())
    assert approval["verbatim"] == "Appproved all for authonomous development"
    began = time.perf_counter()
    if args.resume:
        private = Path(json.loads(args.output.read_text())["private_directory"])
    else:
        private = Path(tempfile.mkdtemp(prefix="cascade-serving-", dir=HOME))
        raw = subprocess.check_output(["git", "archive", "--format=zip", BASE, "c"], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            z.extractall(private)
    c = private / "c"
    env = dict(os.environ)
    env["PATH"] = str(GCC.parent) + os.pathsep + env["PATH"]
    env["TEMP"] = env["TMP"] = str(HOME)
    flags = ["-D_FILE_OFFSET_BITS=64", "-O3", "-march=x86-64-v3",
             "-fopenmp", "-fno-fast-math", "-ffp-contract=off", "-DCOLI_CUDA",
             "-Wno-unused-function", "-Wno-unused-parameter"]
    sources = ["qwen36.c", "qwen36_tier.c", "backend_loader.c", "cu_tier.c"]
    link = ["-lm", "-fopenmp", "-static", "-lpsapi"]
    report = {"base": BASE, "approval": approval["id"], "private_directory": str(private),
              "flags": flags, "link_flags": link, "steps": [], "gpu_jobs": 0,
              "installed_changes": False, "complete": False}
    if args.finish_backend:
        assert args.resume
        for name in ("original-oracle-0.log", "candidate-oracle-0.log", "candidate-oracle-1.log"):
            data = (private / name).read_bytes()
            assert b"PASSED" in data
            report["steps"].append({"reused_oracle_log": name, "log_sha256": digest(data),
                                    "output": data.decode().strip()})
        report["instrumented_header_sha256"] = digest((c / "qwen36_sample.h").read_bytes())
        report["instrumented_engine_sha256"] = digest((c / "qwen36.c").read_bytes())
        report["prior_failures"] = ["CP1252 staging read repaired to UTF-8",
            "cmd setup quoting failed after successful hosts/oracles; no model/GPU work. Reuse hosts; parse reviewed static SET lines."]
        finish_backend(args, report, c, env, private, began)
        return
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    original_header = subprocess.check_output(
        ["git", "show", f"{BASE}:c/qwen36_sample.h"], cwd=ROOT).decode("utf-8")
    if not args.resume:
        report["steps"].append(execute(
            [GCC, *flags, *sources, "-o", "original.exe", *link], c, env, private / "original-build.log"))
    else:
        assert (c / "original.exe").exists()
        report["prior_failure"] = "Original host compiled successfully; staging read then failed CP1252 decoding. Resume uses explicit UTF-8; no GPU/model ran."
    _, _, candidate = generate_header()
    (c / "qwen36_sample.h").write_text(instrument(candidate), encoding="utf-8")
    engine = subprocess.check_output(
        ["git", "show", f"{BASE}:c/qwen36.c"], cwd=ROOT).decode("utf-8")
    old = "if(!q36_serve_start(m,q,&ids,&np,&lo,&clk)) return;"
    assert engine.count(old) == 1
    engine = engine.replace(old, """cascade_reset();
    double cascade_start=now_s();
    if(!q36_serve_start(m,q,&ids,&np,&lo,&clk)) return;
    double cascade_prefill=now_s()-cascade_start;""")
    old = "double dt=now_s()-t0;"
    # Only serve_one_turn; other CLI/mux paths may have similar expressions.
    start = engine.index("static void serve_one_turn(")
    at = engine.index(old, start)
    engine = engine[:at] + engine[at:].replace(old, old + r'''
    fprintf(stderr,"CASCADE {\"request\":\"%s\",\"calls\":%llu,\"rng_calls\":%llu,"
        "\"token_hash\":\"%016llx\",\"profile\":%d,\"sampler_s\":%.9f,"
        "\"prefill_s\":%.9f,\"decode_s\":%.9f,\"radix\":%d}\n",
        q->id,cascade_calls,cascade_rng_calls,cascade_token_hash,cascade_profile,
        cascade_sample_seconds,cascade_prefill,dt,sample_prob_radix_enabled());
    fflush(stderr);
''', 1)
    (c / "qwen36.c").write_text(engine, encoding="utf-8")
    report["instrumented_header_sha256"] = digest((c / "qwen36_sample.h").read_bytes())
    report["instrumented_engine_sha256"] = digest((c / "qwen36.c").read_bytes())
    report["steps"].append(execute(
        [GCC, *flags, *sources, "-o", "candidate.exe", *link], c, env, private / "candidate-build.log"))
    # Exact host configuration sampler oracle, no model/GPU.
    for mode, header in (("original", original_header), ("candidate", candidate)):
        (c / "qwen36_sample.h").write_text(header, encoding="utf-8")
        report["steps"].append(execute(
            [GCC, *flags, "tests/test_qwen36_sample.c", "-o", f"{mode}-oracle.exe", *link],
            c, env, private / f"{mode}-oracle-build.log"))
        for flag in ([0] if mode == "original" else [0, 1]):
            report["steps"].append(execute(
                [c / f"{mode}-oracle.exe"], c, dict(env, DORY_CPU_SAMPLE_RADIX=str(flag)),
                private / f"{mode}-oracle-{flag}.log"))
    (c / "qwen36_sample.h").write_text(instrument(candidate), encoding="utf-8")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    finish_backend(args, report, c, env, private, began)


if __name__ == "__main__":
    main()
