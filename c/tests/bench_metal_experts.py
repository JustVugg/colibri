"""Compare Metal expert scheduling across engines and check every greedy output against a saved binary."""
import argparse
from contextlib import contextmanager
import csv
import ctypes
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import zip_longest
from pathlib import Path

from prefix_serve_harness import ServeEngine

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "c"))
from resource_plan import memory_available

SWITCHES = ("ADAPTIVE", "PROGRESSIVE", "DEFER")
GIB = 1 << 30


def check_memory(gb, slots, working_set=None, *, retries=0):
    """Check the live host before each launch, including the warm-up."""
    # Budget for OLMoE Q4_K_M, a 2048 token context and the shared GPU pool.
    # Leave room for macOS and other apps in addition to the engine estimate.
    model_and_scratch = 6 * GIB
    cpu_cache = min(slots, 64) * 16 * (4 << 20)
    estimate = model_and_scratch + cpu_cache + int(gb * GIB)
    if working_set is not None:
        estimate = max(estimate, int(working_set * GIB))
    required = estimate + 8 * GIB
    # Metal may release a previous process's allocations a little after
    # exit. Wait only for known, normal-pressure readings. Never lower the
    # requirement or start the next process on an unverified estimate.
    for attempt in range(retries + 1):
        available = memory_available()
        level = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                                        text=True).strip()
        if available is not None and level == "1" and available >= required:
            break
        if not available or level != "1" or attempt == retries:
            raise RuntimeError(f"Skipping inference, available bytes={available}, required={required}, "
                               f"memory pressure level={level} (1 is normal)")
        print(f"Waiting for RAM, {available/GIB:.1f} GiB available, {required/GIB:.1f} GiB required", flush=True)
        time.sleep(2)
    print(f"Memory check passed, {available/GIB:.1f} GiB available, "
          f"{required/GIB:.1f} GiB required including 8 GiB headroom", flush=True)


def disk_bytes(pid):
    # Darwin sys/resource.h, rusage_info_v2. Engine cache misses can hit
    # the file cache, so measure physical reads independently.
    class Usage(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("times_and_sizes", ctypes.c_uint64 * 16),
                    ("bytes_read", ctypes.c_uint64), ("bytes_written", ctypes.c_uint64)]
    info = Usage()
    if ctypes.CDLL(None).proc_pid_rusage(pid, 2, ctypes.byref(info)) != 0:
        return None
    return info.bytes_read


def prompts():
    trials = "".join(f"Trial {i} used {i+2} threads and {i+3} GB of cache. Loading the model took "
                     f"{10+i} seconds. The GPU was busy for {35+i*3} percent of the run.\n" for i in range(1, 10))
    return [
        "Explain how a computer uses its CPU, GPU, memory, and storage to run a large language model. "
        "Give a concrete example of each step, from reading the model file through generating the answer, "
        "in about 400 words.",
        "Summarize the following performance observations. Suggest three engineering experiments "
        "and explain each in detail.\n" + trials,
        "Write a Python function for a least recently used cache with a fixed capacity. "
        "Explain its time complexity and give examples.",
        "Explain the following inference engine to a new contributor. Summarize the most important features "
        "and list three benchmarks worth replicating.\n" + (ROOT / "README.md").read_text()[:3800],
    ]


def query(proc, rid, prompt, count, *, rendered=False):
    # At temperature zero the top-1 logprob ID is the emitted token. Check the bytes too.
    data = (prompt if rendered else f"<|user|>\n{prompt}\n<|assistant|>\n").encode()
    header = f"SUBMIT {rid} 0 {len(data)} {count} 0 1 logprobs=1\n".encode()
    ids, pieces, times = [], [], []
    start = time.perf_counter()
    proc.stdin.write(header + data + b"\n")
    proc.stdin.flush()
    while True:
        fields = proc.stdout.readline().split()
        now = time.perf_counter()
        if not fields or fields[0] == b"ERROR":
            raise RuntimeError(f"serve request {rid} failed {fields}")
        if fields[0] in (b"DATA", b"ECHO"):
            body = proc.stdout.read(int(fields[2]))
            if proc.stdout.readline() != b"\n":
                raise ValueError("invalid frame")
            if fields[0] == b"DATA":
                # Qwen flushes the UTF-8 decoder after the last sampled ID.
                if len(fields) == 3 and pieces:
                    pieces[-1] += body.hex()
                    continue
                if len(fields) < 7 or fields[4] != b"1" or fields[3] != fields[6]:
                    raise ValueError(f"non-greedy output {fields}")
                times.append(now)
                ids.append(int(fields[5]))
                pieces.append(body.hex())
        elif fields[0] == b"PROF":
            if len(times) < 2 or int(fields[3]) != len(ids):
                raise ValueError(f"incomplete response {fields}")
            return dict(prompt_tokens=int(fields[2]), ids=ids, pieces=pieces,
                        first_s=times[0]-start, decode_s=times[-1]-times[0])


def counters(log):
    def last(pattern, missing=0):
        found = re.findall(pattern, log)
        return int(found[-1]) if found else missing
    return dict(waits=last(r"(\d+) waits\b", None), loads=last(r"disk loads (\d+)"),
                borrowed_hits=last(r"returned, (\d+) hits"), async_reads=last(r"decode layers, (\d+) reads"),
                overlapped=last(r"(\d+) loads with outstanding batches"), deferred=last(r"deferred: (\d+) joins"))


@contextmanager
def model_directory(args):
    if not getattr(args, "fresh_file", False):
        yield args.model.resolve()
        return
    # Each launch sees a new inode. Clones share storage and leave both
    # the original file and the system-wide page cache undisturbed.
    model = args.model.resolve()
    metadata = json.loads((model / "gguf.json").read_text())
    if metadata.get("parts", 1) != 1 or metadata.get("mode") != "link":
        raise ValueError("--fresh-file needs a linked, single-part GGUF")
    with tempfile.TemporaryDirectory(dir=args.out.resolve()) as tmp:
        snap = Path(tmp) / "model.colibri"
        snap.mkdir()
        for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
            if (model / name).is_file():
                shutil.copyfile(model / name, snap / name)
        dest = Path(tmp) / "model.gguf"
        src = model / metadata["gguf"]
        lib = ctypes.CDLL(None, use_errno=True)
        if lib.clonefile(os.fsencode(src), os.fsencode(dest), 0):
            code = ctypes.get_errno()
            raise OSError(code, f"clonefile failed ({os.strerror(code)}), use the same APFS volume")
        metadata["gguf"] = str(dest)
        (snap / "gguf.json").write_text(json.dumps(metadata))
        yield snap


def run(args, mode, trial, batch):
    with model_directory(args) as model:
        return run_model(args, mode, trial, batch, model)


def run_model(args, mode, trial, batch, model):
    family = getattr(args, "family", "olmoe")
    resident = getattr(args, "resident", False)
    dedicated = getattr(args, "dedicated", False)
    builds = getattr(args, "compare_builds", False)
    env = dict(SNAP=str(model), SERVE="1", OMP_NUM_THREADS=str(args.threads), USAGE_SAVE="0",
               COLI_PREFIX_STORE="0", COLI_TIMERS="1")
    if dedicated:
        env.update(COLI_METAL="1", COLI_VULKAN="0", Q38_METAL_DEC="1", Q38_DIRECT="1")
    else:
        env.update(COLI_VULKAN="1", COLI_VK_CHAIN="1", COLI_VK_TIER="1", COLI_VK_TIER_DECODE="1",
                   COLI_VK_TIER_GB=str(args.gb))
        if not builds:
            env["COLI_VK_CHAIN_MOE"] = str(int(mode == "resident"))
    if family == "olmoe":
        env.update(CTX="2048", PILOT="0")
    elif family == "qwen38":
        env.update(Q38_MAXT="2048", COLI_LOOKUP="0", Q38_MTP="0")
    else:
        env.update(CTX_MAX="2048", PIN="off")
    if not builds:
        for key in SWITCHES:
            env["COLI_METAL_" + key] = str(int(mode in (key.lower(), "combined")))
    exe = args.reference if mode == "reference" else args.engine
    # The default guard is conservative for the documented small test fixtures.
    # Budget larger checkpoints explicitly, including both caches and scratch.
    extra = getattr(args, "extra_gib", 0)
    check_memory((0 if dedicated else args.gb) + extra, args.slots, getattr(args, "working_set_gib", None),
                 retries=10 if builds else 0)
    start = time.perf_counter()
    engine = ServeEngine(exe.resolve(), [args.slots, 8], env, reuse=False)
    ready_s = time.perf_counter() - start
    path = args.out / f"{trial}-{mode}"
    try:
        before = disk_bytes(engine.p.pid)
        rows = [query(engine.p, i, prompt, args.tokens, rendered=builds) for i, prompt in enumerate(batch)]
        after = disk_bytes(engine.p.pid)
    finally:
        log = engine.close()
        path.with_suffix(".log").write_text(log)
    if dedicated:
        active = re.search(r"decode on the GPU: [1-9]\d* layers", log) and "chain on Metal" not in log
        if re.search(r"\b[1-9]\d* failed;", log):
            raise RuntimeError(f"Metal failures in {path}.log")
    else:
        active = "chain on Metal" in log and f"tier {family} turn:" in log
    if engine.p.returncode or not active:
        raise RuntimeError(f"expected active Metal diagnostics in {path}.log")
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    stats = counters(log)
    steps = re.findall(r"(\d+) layer steps(?: with the routed|') experts in the frame", log)
    stats["resident_steps"] = int(steps[-1]) if steps else 0
    if dedicated:
        stats["loads"] = sum(map(int, re.findall(r"decode RAM \d+ hits, (\d+) disk", log)))
        for name, pattern in (("resident_steps", r"(\d+) layers routed on the GPU"),
                              ("early_batches", r"(\d+) early expert batches"),
                              ("command_buffers", r"layers in (\d+) command buffers")):
            values = re.findall(pattern, log)
            stats[name] = int(values[-1]) if values else 0
        # Upstream dispatches one command buffer per flush. The trial also
        # reports the batches submitted without waiting on the host.
        stats["flushes"] = stats["command_buffers"] - stats["early_batches"]
    if resident and (dedicated or mode == "trial") and not stats["resident_steps"]:
        raise RuntimeError(f"expected resident GPU routing in {path}.log")
    if not builds and mode != "resident" and stats["resident_steps"]:
        raise RuntimeError(f"unexpected device routing in {path}.log")
    if resident and not dedicated and not re.search(r"device (\d+) of \1 routed experts", log):
        raise RuntimeError(f"expected a fully resident tier in {path}.log")
    stats["disk_bytes"] = after - before if None not in (after, before) else None
    if getattr(args, "fresh_file", False) and not stats["disk_bytes"]:
        raise RuntimeError(f"could not verify physical reads in {path}.log")
    return rows, ready_s, stats


def compare(rows, reference):
    differences = []
    if len(rows) != len(reference):
        return "different prompt counts"
    for i, (row, expected) in enumerate(zip(rows, reference)):
        actual = zip(row["ids"], row["pieces"])
        wanted = zip(expected["ids"], expected["pieces"])
        for j, (a, b) in enumerate(zip_longest(actual, wanted)):
            if a != b:
                differences.append(f"prompt {i+1} token {j+1}")
                break
    return ", ".join(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--engine", type=Path, default=ROOT / "c/olmoe")
    parser.add_argument("--model", type=Path, required=True, help="linked GGUF model directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=["olmoe", "qwen38", "inkling"], default="olmoe")
    parser.add_argument("--compare-builds", action="store_true",
                        help="compare two unmodified runtime configurations using the model's chat template")
    parser.add_argument("--dedicated", action="store_true", help="benchmark Qwen's dedicated Metal decoder")
    parser.add_argument("--working-set-gib", type=float,
                        help="explicit peak estimate for a streamed model (includes caches, scratch and dense weights)")
    parser.add_argument("--resident", action="store_true", help="test fully resident GPU routing")
    parser.add_argument("--fresh-file", action="store_true", help="new APFS clone per launch, verify physical reads")
    parser.add_argument("--extra-gib", type=float, default=0, help="extra memory required beyond the small fixture budget")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=65)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--gb", type=float, default=1.5)
    parser.add_argument("--prompts", type=Path, help="JSON array of prompt strings")
    args = parser.parse_args()
    if args.extra_gib < 0:
        parser.error("extra memory cannot be negative")
    manifest = json.loads((args.model / "gguf.json").read_text())
    if args.dedicated and (not args.compare_builds or args.family != "qwen38"):
        parser.error("--dedicated requires --compare-builds --family qwen38")
    if args.compare_builds and args.family == "olmoe":
        parser.error("--compare-builds supports Qwen4 and Inkling-2")
    if args.working_set_gib is None:
        args.extra_gib += max(0, manifest["size"] / GIB - 4)
    elif not args.working_set_gib > 0:
        parser.error("working set estimate must be positive")
    if args.fresh_file and (args.resident or args.family != "qwen38"):
        parser.error("--fresh-file is for the partially resident Qwen GGUF direct reader")
    if args.slots < 1 or args.gb <= 0:
        parser.error("set a positive cache size and slot count")
    for key in SWITCHES:
        os.environ.pop("COLI_METAL_" + key, None)
    if args.compare_builds:
        # In re-used shells an earlier ablation must not silently override
        # the defaults on either revision.
        for name in ("COLI_VK_CHAIN_MOE", "Q38_METAL_ROUTE", "Q38_EXPERT_PARALLEL_READS"):
            os.environ.pop(name, None)
    if args.rounds < 1 or args.tokens < 2:
        parser.error("need at least one round and two tokens")
    args.out.mkdir(exist_ok=True, parents=True)
    batch = json.loads(args.prompts.read_text()) if args.prompts else prompts()
    if not batch:
        parser.error("no prompts")
    (args.out / "prompts.json").write_text(json.dumps(batch, indent=2))
    if args.compare_builds:
        from openai_server import render_chat_qwen4, render_chat_inkling2
        render = render_chat_qwen4 if args.family == "qwen38" else render_chat_inkling2
        batch = [render([dict(role="user", content=p)], enable_thinking=False) for p in batch]
        (args.out / "rendered.json").write_text(json.dumps(batch, indent=2))
    modes = ["reference", "control", "adaptive", "progressive", "defer", "combined"]
    if args.resident:
        modes = ["reference", "control", "resident"]
    if args.compare_builds:
        modes = ["reference", "trial"]
    # Warm up in a separate process. Keep the same initial tier state for each trial.
    reference, _, _ = run(args, "reference", 0, batch)
    if args.compare_builds:
        warmup, _, _ = run(args, "trial", 0, batch)
        difference = compare(warmup, reference)
        if difference:
            raise SystemExit(f"warm-up mismatch: {difference}")
    results = []
    failed = False
    for trial in range(1, args.rounds + 1):
        for mode in modes:
            rows, ready, stats = run(args, mode, trial, batch)
            diff = compare(rows, reference)
            active = dict(adaptive=stats["borrowed_hits"], progressive=stats["async_reads"],
                          defer=stats["deferred"])
            if args.resident:
                active = {"resident": stats["resident_steps"]}
            checks = list(active) if mode == "combined" else [mode] if mode in active else []
            inactive = ",".join(k for k in checks if not active[k])
            failed |= bool(diff or inactive)
            n = sum(len(row["ids"]) for row in rows)
            first = sum(row["first_s"] for row in rows)
            decode = sum(row["decode_s"] for row in rows)
            result = dict(trial=trial, mode=mode, tokens=n, first_total_s=first, decode_tps=(n-len(rows))/decode,
                          total_s=first+decode, ready_s=ready, **stats, first_mismatches=diff, inactive=inactive)
            results.append(result)
            with (args.out / "trials.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=result.keys())
                writer.writeheader()
                writer.writerows(results)
            print(trial, mode, f"{result['decode_tps']:.2f} tok/s", diff or "match", inactive, flush=True)
        shift = 1 if args.resident or args.compare_builds else 3
        modes = modes[shift:] + modes[:shift]
    for mode in modes:
        group = [r for r in results if r["mode"] == mode]
        print(mode, "medians", *(f"{k}={statistics.median(r[k] for r in group):.3f}"
                                 for k in ("first_total_s", "decode_tps", "total_s")))
    if failed:
        raise SystemExit("token mismatch or inactive feature, see trials.csv")


if __name__ == "__main__":
    main()
