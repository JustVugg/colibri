"""Identity-gated original C-cache continuation; no forced rebuild or GPU job."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import struct
import subprocess
import time
import zipfile
from run_full_regression import APPENDED, UTIL
from run_regression import ROOT, OUT, OwnedJob


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_pe(raw):
    if len(raw) < 64 or raw[:2] != b"MZ":
        return False
    offset = struct.unpack_from("<I", raw, 60)[0]
    if offset + 24 > len(raw) or raw[offset:offset + 4] != b"PE\0\0":
        return False
    machine, sections = struct.unpack_from("<HH", raw, offset + 4)
    optional = struct.unpack_from("<H", raw, offset + 20)[0]
    start = offset + 24 + optional
    if (machine != 0x8664 or not 0 < sections <= 96 or optional < 112 or
            start + sections * 40 > len(raw) or
            struct.unpack_from("<H", raw, offset + 24)[0] != 0x20B):
        return False
    for section in range(sections):
        size, location = struct.unpack_from("<II", raw, start + section * 40 + 16)
        if size and location + size > len(raw):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--plan", type=Path, default=OUT / "C-cache-continuation-plan.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--admission", type=Path, default=OUT / "C-cache-preflight.json")
    args = parser.parse_args()
    target = args.output or OUT / ("C-cache-continuation-results.json" if args.execute else "C-cache-preflight.json")
    assert not target.exists(), "No implicit retry/overwrite"
    plan_path = args.plan
    plan = json.loads(plan_path.read_text())
    if plan.get("extends"):
        plan = dict(json.loads((OUT / plan["extends"]).read_text()), **plan)
    full = json.loads((OUT / "full-regression-results.json").read_text())
    cache = json.loads((OUT / "full-regression-cache-inventory.json").read_text())
    private = Path(full["private_directory"])
    c = private / "c"
    if args.execute:
        admission = json.loads(args.admission.read_text())
        binding = json.loads((OUT / "prefix-fixture-binding-results.json").read_text())
        assert admission["complete"] and binding["complete"]
        assert admission["plan_sha256"] == digest(plan_path), "admission plan drift"
        assert admission["source_commit"] == full["source_commit"], "admission source drift"
    assert (c / "cascade-inventory.mk").read_text() == APPENDED
    make = full["make_command"]
    cc = next(x[3:] for x in make if x.startswith("CC="))
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CC=cc, OS="Windows_NT",
               OMP_NUM_THREADS="2", COLI_NO_OMP_TUNE="1", COLI_CUDA="0",
               COLI_CUDA_CHAIN="0", DORY_CPU_SAMPLE_RADIX="1", USAGE_SAVE="0")
    env["PATH"] = str(Path(cc).parent) + os.pathsep + str(UTIL) + os.pathsep + env["PATH"]
    report = {"experiment": plan["id"], "preflight": not args.execute,
              "source_commit": full["source_commit"], "plan_sha256": digest(plan_path),
              "driver_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
              "driver_sha256": digest(Path(__file__)),
              "original_receipt_sha256": digest(OUT / "full-regression-results.json"),
              "private_directory": str(private), "steps": [], "C_tests": [],
              "complete": False, "GPU_jobs": 0, "old_negatives_waived": False,
              "G5": plan["G5"]}
    began = time.perf_counter()
    prefix = "continue-C" if args.execute else "preflight-C"
    if plan.get("log_label"):
        prefix += "-" + plan["log_label"]

    def checkpoint():
        report["wall_s"] = time.perf_counter() - began
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(command, name, limit):
        remaining = (1900 if args.execute else 60) - (time.perf_counter() - began)
        if remaining <= 0:
            raise TimeoutError("C continuation budget")
        log = private / (prefix + "-" + name + ".log")
        assert not log.exists(), "Preserve existing logs"
        job, proc = OwnedJob(), None
        start = time.perf_counter()
        timed_out = False
        try:
            with log.open("wb") as stream:
                proc = subprocess.Popen([str(x) for x in command], cwd=c, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT)
                job.assign(proc)
                try:
                    proc.wait(timeout=min(limit, remaining))
                except subprocess.TimeoutExpired:
                    timed_out = True
        finally:
            job.close()
            if proc:
                proc.wait(timeout=10)
            row = {"name": name, "exit_code": proc.returncode if proc else None,
                   "timed_out": timed_out, "wall_s": time.perf_counter() - start,
                   "private_log": log.name, "log_sha256": digest(log), "owned_job_closed": True}
            report["steps"].append(row)
            checkpoint()
        print(json.dumps(row), flush=True)
        return row

    checkpoint()
    try:
        raw = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive",
                                       "--format=zip", full["source_commit"], "c"], cwd=ROOT)
        source_checks = 0
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for name in archive.namelist():
                if name.endswith((".c", ".h", ".inc", ".cuh", ".cu")):
                    data = archive.read(name)
                    assert (private / name).read_bytes() == data, "cached source changed: " + name
                    current = ROOT / name
                    assert current.read_bytes().replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n"), "branch native source changed: " + name
                    source_checks += 1
        report["native_source_files_verified"] = source_checks
        report["source_identity_scope"] = "Cached native files exact versus frozen Git blobs; current branch compared after LF/CRLF transport normalization only"
        sealed = [r for r in cache["artifacts"] if r["available"]]
        for entry in sealed:
            binary = c / entry["binary"]
            assert digest(binary) == entry["sha256"], "cache binary changed"
            assert digest(binary.with_suffix(".d")) == entry["depfile_sha256"], "cache depfile changed"
            assert valid_pe(binary.read_bytes()), "incomplete cached PE: " + entry["binary"]
        report["sealed_cache_verified"] = len(sealed)
        version = subprocess.check_output([cc, "--version"], env=env).decode().splitlines()[0]
        expected = json.loads((OUT / "serving-build.json").read_text())["compiler"]
        assert version == expected, "toolchain version drift"
        report.update(compiler_version=version, compiler_sha256_now=digest(Path(cc)),
                      compiler_seal_scope="Historical build receipts pin path/version, not old compiler binary bytes; current hash is not retrospective reconstruction")
        inventory = run([*make, "cascade-inventory"], "inventory", 30)
        assert inventory["exit_code"] == 0 and not inventory["timed_out"]
        bins = (c / "cascade-test-bins.txt").read_text().split()
        assert bins == full["C_inventory"]
        assert (c / "cascade-flags.txt").read_text() == full["Make_expanded_configuration"]
        report["configured_entries"] = len(bins)
        unique_bins = list(dict.fromkeys(bins))
        report["configured_unique_entries"] = len(unique_bins)
        report["duplicate_aliases"] = {name: bins.count(name) for name in unique_bins if bins.count(name) > 1}
        if not args.execute:
            dry = run([*make, "-n", "cascade-build"], "remaining-dry-run", 30)
            assert dry["exit_code"] == 0 and not dry["timed_out"]
            text = (private / dry["private_log"]).read_text(encoding="utf-8", errors="replace")
            outputs = []
            for line in re.sub(r"\\\r?\n[ \t]*", " ", text).splitlines():
                try:
                    words = shlex.split(line)
                except ValueError:
                    continue
                if "-o" in words and words.index("-o") + 1 < len(words):
                    outputs.append(words[words.index("-o") + 1].replace("\\", "/"))
            redo = sorted(set(outputs) & {r["binary"] for r in sealed})
            report["planned_outputs"] = outputs
            report["sealed_entries_planned_for_rebuild"] = redo
            allowed = set(plan.get("allowed_cached_rebuilds", []))
            assert set(redo) <= allowed, "unexpected cached artifact invalidation; no compilation released"
            report["complete"] = True
        else:
            allowed = plan.get("allowed_cached_rebuilds", [])
            preserved = []
            backup = private / ("sealed-before-" + plan.get("log_label", "continuation"))
            assert not backup.exists(), "Do not overwrite prior cache preservation"
            backup.mkdir()
            for name in allowed + plan.get("preserve_rebuilt_objects", []):
                path = c / name
                if path.exists():
                    saved = backup / name
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, saved)
                    preserved.append({"path": name, "before_sha256": digest(path),
                                      "saved_relative_path": str(saved.relative_to(private)).replace("\\", "/")})
            report["preserved_prior_artifacts"] = preserved
            checkpoint()
            build = run([*make, "-j4", "cascade-build"], "remaining-build", 1200)
            assert build["exit_code"] == 0 and not build["timed_out"], "C build HOLD, no retry"
            report["C_build_complete"] = True
            report["refreshed_artifacts"] = [{"path": r["path"], "before_sha256": r["before_sha256"],
                                             "after_sha256": digest(c / r["path"])} for r in preserved]
            report["unrefreshed_sealed_entries_preserved"] = all(
                digest(c / r["binary"]) == r["sha256"] for r in sealed if r["binary"] not in allowed)
            assert report["unrefreshed_sealed_entries_preserved"], "unapproved cached binary replacement"
            start = time.perf_counter()
            execution_bins = unique_bins if plan.get("duplicate_inventory_entries") else bins
            for index, binary in enumerate(execution_bins):
                remaining = 600 - (time.perf_counter() - start)
                if remaining <= 0:
                    raise TimeoutError("C execution budget")
                path = c / binary
                assert valid_pe(path.read_bytes()), "invalid native test PE"
                row = run([path], f"test-{index:04d}", min(60, remaining))
                text = (private / row["private_log"]).read_text(encoding="utf-8", errors="replace")
                skips = [s for s in text.splitlines() if re.search(r"\bskip(?:ped)?\b", s, re.I)]
                status = ("failed" if row["exit_code"] != 0 or row["timed_out"] else
                          "zero_exit_with_skip_text_not_full_pass_credit" if skips else "pass")
                report["C_tests"].append({"binary": binary, "sha256": digest(path),
                                          **row, "status": status, "skip_text": skips[:20]})
                checkpoint()
            report["complete"] = len(report["C_tests"]) == len(execution_bins)
            report["all_native_exits_successful"] = all(r["exit_code"] == 0 and not r["timed_out"] for r in report["C_tests"])
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({k: report.get(k) for k in
                          ("complete", "native_source_files_verified", "sealed_cache_verified",
                           "sealed_entries_planned_for_rebuild", "C_build_complete",
                           "all_native_exits_successful", "error", "wall_s", "G5")}))


if __name__ == "__main__":
    main()
