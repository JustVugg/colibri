"""Bounded native Q36 trial. Explicit approval, private artifacts, owned cleanup."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import threading
import time

OUT = Path(__file__).resolve().parents[3] / "docs/experiments/cascade"


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def validate_environment(env):
    """Source-derived launch contract; reject configuration errors before spawn."""
    for name, value in (("COLI_CUDA", "1"), ("COLI_CUDA_CHAIN", "1"),
                        ("KV_SLOTS", "1"), ("COLI_KV_PREFIX", "0"),
                        ("COLI_LOOKUP", "0"), ("Q36_MTP", "0")):
        if env.get(name) != value:
            raise ValueError(f"native serving preflight requires {name}={value}")


class Memory(C.Structure):
    _fields_ = [("cb", C.c_ulong), ("PageFaultCount", C.c_ulong)] + [
        (name, C.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
        "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]


class GpuMemory(C.Structure):
    _fields_ = [(k, C.c_ulonglong) for k in ("total", "free", "used")]


class Util(C.Structure):
    _fields_ = [("gpu", C.c_uint), ("memory", C.c_uint)]


class Observer:
    def __init__(self, proc):
        self.proc = proc
        self.stop = threading.Event()
        self.samples = []
        self.cost = 0.
        self.nv = C.WinDLL("nvml.dll")
        if self.nv.nvmlInit_v2() != 0:
            raise RuntimeError("NVML init refused")
        self.device = C.c_void_p()
        if self.nv.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.device)) != 0:
            raise RuntimeError("NVML device mapping refused")
        self.psapi = C.WinDLL("psapi")
        self.psapi.GetProcessMemoryInfo.argtypes = [C.c_void_p, C.c_void_p, C.c_ulong]
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while not self.stop.is_set():
            t = time.perf_counter()
            m, g, u = Memory(), GpuMemory(), Util()
            m.cb = C.sizeof(m)
            ok = self.psapi.GetProcessMemoryInfo(int(self.proc._handle), C.byref(m), m.cb)
            if ok and self.nv.nvmlDeviceGetMemoryInfo(self.device, C.byref(g)) == 0:
                self.nv.nvmlDeviceGetUtilizationRates(self.device, C.byref(u))
                self.samples.append({"t": t, "rss": m.WorkingSetSize, "peak_rss": m.PeakWorkingSetSize,
                                     "private": m.PrivateUsage, "gpu_used": g.used,
                                     "gpu_util": u.gpu})
            self.cost += time.perf_counter() - t
            self.stop.wait(.05)

    def summary(self):
        s = list(self.samples)
        return {"samples": len(s), "target_interval_s": .05, "observer_api_seconds": self.cost,
                "engine_peak_working_set_bytes": max((x["peak_rss"] for x in s), default=None),
                "engine_sampled_peak_private_bytes": max((x["private"] for x in s), default=None),
                "total_device_sampled_peak_used_bytes": max((x["gpu_used"] for x in s), default=None),
                "total_device_min_used_bytes": min((x["gpu_used"] for x in s), default=None),
                "total_device_util_range_pct": [min((x["gpu_util"] for x in s), default=None),
                                                max((x["gpu_util"] for x in s), default=None)],
                "scope": "engine process; total GPU includes desktop/foreign allocations. Sampled GPU peak is a lower bound, not isolated process VRAM."}

    def close(self):
        self.stop.set()
        self.thread.join(2)
        self.nv.nvmlShutdown()


def loaded_modules(proc):
    ps = C.WinDLL("psapi")
    ps.EnumProcessModulesEx.argtypes = [C.c_void_p, C.c_void_p, C.c_ulong, C.c_void_p, C.c_ulong]
    ps.GetModuleFileNameExW.argtypes = [C.c_void_p, C.c_void_p, C.c_wchar_p, C.c_ulong]
    modules = (C.c_void_p * 2048)()
    needed = C.c_ulong()
    if not ps.EnumProcessModulesEx(int(proc._handle), modules, C.sizeof(modules), C.byref(needed), 3):
        raise RuntimeError("actual module enumeration refused")
    found = {}
    for item in modules[:needed.value // C.sizeof(C.c_void_p)]:
        path = C.create_unicode_buffer(32768)
        if ps.GetModuleFileNameExW(int(proc._handle), item, path, len(path)):
            name = Path(path.value).name.lower()
            if name == "coli_cuda.dll" or name.startswith("cudart64_"):
                found[name] = {"path": path.value, "sha256": fingerprint(path.value)}
    if "coli_cuda.dll" not in found:
        raise RuntimeError("private CUDA backend was not actually loaded")
    return found


class Engine:
    def __init__(self, exe, env, timeout_s=240, expect_diagnostics=True):
        self.begin = time.perf_counter()
        self.deadline = self.begin + timeout_s
        self.events = queue.Queue()
        self.diagnostics = {}
        self.expect_diagnostics = expect_diagnostics
        self.logs = []
        self.proc = subprocess.Popen([str(exe)], cwd=exe.parent, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.observer = None
        threading.Thread(target=self.read_output, daemon=True).start()
        threading.Thread(target=self.read_error, daemon=True).start()
        try:
            self.observer = Observer(self.proc)
            while True:
                kind, fields, data, stamp = self.event()
                if "READY" in fields[0]:
                    break
            self.load_s = time.perf_counter() - self.begin
            self.modules = loaded_modules(self.proc)
        except BaseException:
            self.close()
            raise

    def event(self):
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("240s owned-process deadline")
        try:
            event = self.events.get(timeout=remaining)
        except queue.Empty:
            raise TimeoutError("owned engine read deadline")
        if event[0] == "EOF":
            raise RuntimeError("engine EOF: " + "\n".join(self.logs[-15:]))
        return event

    def read_output(self):
        try:
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                fields = line.decode(errors="replace").strip().split()
                if not fields:
                    continue
                data = None
                if fields[0] == "DATA":
                    data = self.proc.stdout.read(int(fields[2]))
                    self.proc.stdout.readline()
                self.events.put((fields[0], fields, data, time.perf_counter()))
        finally:
            self.events.put(("EOF", [], None, time.perf_counter()))

    def read_error(self):
        for line in self.proc.stderr:
            text = line.decode(errors="replace").strip()
            self.logs.append(text)
            if text.startswith("CASCADE "):
                d = json.loads(text[8:])
                self.diagnostics[d["request"]] = d

    def ask(self, rid, text, count, temp):
        raw = text.encode()
        start = time.perf_counter()
        self.proc.stdin.write(f"SUBMIT {rid} 0 {len(raw)} {count} {temp} 1\n".encode() + raw + b"\n")
        self.proc.stdin.flush()
        chunks, stamps, profile = [], [], None
        accepted = None
        while True:
            kind, fields, data, stamp = self.event()
            if kind == "ACCEPT":
                accepted = int(fields[2])
            elif kind == "DATA":
                chunks.append(data)
                stamps.append(stamp)
            elif kind == "PROF":
                profile = fields[1:]
            elif kind == "ERROR":
                raise RuntimeError("native request error: " + " ".join(fields))
            elif kind == "DONE":
                if fields[1] != rid:
                    raise RuntimeError("mismatched request DONE")
                done = fields
                end = stamp
                break
        # stderr record precedes DONE in native code, but the pipe reader can lag.
        until = min(self.deadline, time.perf_counter() + 2)
        while getattr(self, "expect_diagnostics", True) and rid not in self.diagnostics and time.perf_counter() < until:
            time.sleep(.001)
        diag = self.diagnostics.get(rid)
        generated = int(done[3])
        intervals = [b-a for a, b in zip(stamps, stamps[1:])]
        elapsed = end-start
        result = {"request": rid, "prompt_tokens": accepted, "generated_tokens": generated,
            "limit_reached": int(done[8]), "wall_s": elapsed,
            "ttft_s": stamps[0]-start if stamps else None,
            "inter_DATA_s": intervals,
            "emitted_tokens_per_total_wall_s": generated / elapsed,
            "native_decode_tokens_per_s": float(done[4]),
            "output_sha256": hashlib.sha256(b"".join(chunks)).hexdigest(),
            "output_bytes": sum(map(len, chunks)), "native_PROF": profile, "diagnostic": diag}
        if diag:
            result["prefill_tokens_per_s"] = accepted / diag["prefill_s"] if diag["prefill_s"] else None
            if diag["profile"]:
                result["sampler_fraction_request_wall"] = diag["sampler_s"] / elapsed
                result["sampler_fraction_native_decode_wall"] = diag["sampler_s"] / diag["decode_s"]
                f = result["sampler_fraction_request_wall"]
                result["ideal_full_removal_upper_gain_pct"] = 100 * (1/(1-f)-1) if f < 1 else None
        print(json.dumps({k: result[k] for k in
              ("request", "prompt_tokens", "generated_tokens", "wall_s", "ttft_s")}), flush=True)
        return result

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.close()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()  # only this exact Popen-owned engine
                    self.proc.wait(timeout=5)
        finally:
            if self.observer:
                self.observer.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["diagnostic", "screen"], required=True)
    args = p.parse_args()
    approval = json.loads((OUT / "autonomous-approval.json").read_text())
    assert approval["id"] == "CASCADE-AUTH-20261129-001"
    build = json.loads((OUT / "serving-build.json").read_text())
    assert build["complete"]
    plan = json.loads((OUT / "serving-admission.json").read_text())
    prompts = json.loads((OUT / "serving-prompts.json").read_text())
    exe = Path(build["private_directory"]) / "c/candidate.exe"
    assert fingerprint(exe) == build["artifacts"]["candidate.exe"]["sha256"]
    for name in ("coli_cuda.dll",):
        assert fingerprint(exe.parent / name) == build["artifacts"][name]["sha256"]
    # Do not import arbitrary installed tuning/environment variables.
    keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
            "appdata", "localappdata", "userprofile", "programdata"}
    env = {k: v for k, v in os.environ.items() if k.lower() in keep}
    env.update(plan["environment"])
    env["SNAP"] = str(Path(os.environ["LOCALAPPDATA"]) / "Colibri/models/qwen35-9b-q6")
    env["CASCADE_SAMPLE_PROFILE"] = "1" if args.phase == "diagnostic" else "0"
    validate_environment(env)
    report = {"experiment": plan["id"], "phase": args.phase, "approval": approval["id"],
              "source_build": build["base"], "artifacts": build["artifacts"],
              "conditions": plan["environment"], "runs": [], "complete_pairs": [],
              "complete": False, "model_gain": None, "production_changed": False,
              "isolation": "one experimental engine at a time; desktop remains active, no exclusive physical-GPU claim"}
    report["measurement_scope"] = "native SUBMIT/DATA/DONE serving, not HTTP/OpenCode agent latency"
    report["runner_sha256"] = fingerprint(Path(__file__))
    destination = OUT / ("serving-" + args.phase + ".json")
    if destination.exists():
        raise RuntimeError("Refusing to overwrite prior model evidence; review explicitly before another campaign")
    campaign = time.perf_counter()
    atomic(destination, report)
    try:
        if args.phase == "screen":
            prior = json.loads((OUT / "serving-diagnostic.json").read_text())
            assert prior["complete"] and not prior.get("error")
            if not all(r["worth_screening"] for r in prior["runs"]):
                raise RuntimeError("Phase A does not admit phase B")
            blocks = [(block, rep, flag) for block in ("short", "long")
                      for rep in range(2) for flag in ([0, 1] if rep == 0 else [1, 0])]
        else:
            blocks = [(block, 0, 0) for block in ("short", "long")]
        for block, repeat, flag in blocks:
            if time.perf_counter() - campaign > 1800:
                raise TimeoutError("campaign wall cap")
            run = {"block": block, "repeat": repeat, "radix": flag, "requests": [], "complete": False}
            report["runs"].append(run)
            atomic(destination, report)
            ledger_path = OUT / "serving-start-ledger.json"
            ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {
                "experiment": plan["id"], "maximum_starts": plan["cost_bounds"]["total_model_process_starts_max"], "attempts": []}
            ledger["maximum_starts"] = plan["cost_bounds"]["total_model_process_starts_max"]
            if len(ledger["attempts"]) >= ledger["maximum_starts"]:
                raise RuntimeError("published start bound exhausted; no implicit retry")
            ledger["attempts"].append({"phase": args.phase, "block": block,
                                       "repeat": repeat, "radix": flag, "reserved": True})
            atomic(ledger_path, ledger)
            engine = None
            try:
                engine = Engine(exe, dict(env, DORY_CPU_SAMPLE_RADIX=str(flag)))
                run["load_s"] = engine.load_s
                run["loaded_modules"] = engine.modules
                for name, item in engine.modules.items():
                    if name in build["artifacts"]:
                        assert item["sha256"] == build["artifacts"][name]["sha256"]
                    assert Path(item["path"]).parent == exe.parent
                run["warmup"] = engine.ask("warmup", prompts["short"], 8, 0.)
                if not any(re.search(r"\[chain\] qwen36: 32 layers on CUDA device", x) for x in engine.logs):
                    raise RuntimeError("required full CUDA chain not reached; no CPU fallback trial")
                for name, temperature in (("greedy", 0.), ("sampled", .7)):
                    result = engine.ask(name, prompts[block], 32, temperature)
                    assert result["prompt_tokens"] + 32 <= 2048
                    frozen = next(b["actual_native_tokens"] for b in plan["workload_blocks"] if b["id"] == block)
                    if frozen is not None:
                        assert result["prompt_tokens"] == frozen, "native prompt count drift"
                    assert result["diagnostic"] and result["diagnostic"]["radix"] == flag
                    assert result["diagnostic"]["rng_calls"] == (0 if temperature == 0 else result["diagnostic"]["calls"])
                    run["requests"].append(result)
                sampled = run["requests"][-1]
                if args.phase == "diagnostic":
                    run["worth_screening"] = sampled["generated_tokens"] >= 8 and sampled["ideal_full_removal_upper_gain_pct"] >= 3
                run["complete"] = True
            finally:
                if engine:
                    run["memory"] = engine.observer.summary()
                    run["private_native_log_sha256"] = hashlib.sha256("\n".join(engine.logs).encode()).hexdigest()
                    log = exe.parent.parent / f'{args.phase}-{block}-{repeat}-{flag}.log'
                    log.write_text("\n".join(engine.logs) + "\n", encoding="utf-8")
                    run["private_native_log_basename"] = log.name
                    engine.close()
                    run["exit_code"] = engine.proc.returncode
                    run["owned_process_exited"] = engine.proc.poll() is not None
            if args.phase == "screen":
                group = [r for r in report["runs"] if r["block"] == block and r["repeat"] == repeat]
                if len(group) == 2:
                    off = next(r for r in group if r["radix"] == 0)
                    on = next(r for r in group if r["radix"] == 1)
                    for a, b in zip(off["requests"], on["requests"]):
                        for key in ("output_sha256", "generated_tokens", "prompt_tokens", "limit_reached"):
                            assert a[key] == b[key], (block, key)
                        for key in ("token_hash", "calls", "rng_calls"):
                            assert a["diagnostic"][key] == b["diagnostic"][key], (block, key)
                    report["complete_pairs"].append({"block": block, "repeat": repeat,
                        "exact_outputs_and_rng_calls": True,
                        "sampled_request_rate_change_pct": 100*(off["requests"][1]["wall_s"]/on["requests"][1]["wall_s"]-1),
                        "greedy_control_rate_change_pct": 100*(off["requests"][0]["wall_s"]/on["requests"][0]["wall_s"]-1)})
            atomic(destination, report)
        report["complete"] = True
    except BaseException as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["total_wall_seconds"] = time.perf_counter() - campaign
        atomic(destination, report)
        print(json.dumps({"phase": args.phase, "complete": report["complete"],
                          "runs": len(report["runs"]), "error": report.get("error"),
                          "total_wall_seconds": report["total_wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
