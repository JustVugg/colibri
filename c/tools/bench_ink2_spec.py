#!/usr/bin/env python3
"""Single-stream A/B of Inkling-2's drafters over the SERVE protocol (inkling2_mtp.h).

Each arm is an engine process with the base environment plus the arm's own variables. Arms run in
the given order (ABBA...), each process serving: a warm-up, then every prompt greedy and at the
sampled temperature. Per request: decode tok/s (first DATA frame to DONE, so the prompt is not
counted), tokens per forward (PROF's forwards: 1.0 for plain decode) and the text, so greedy
output can be compared across arms byte for byte.

usage: bench_ink2_spec.py --exe ./inkling --model /path/to/inkling2 --order ABBAABBA
                          --arm A= --arm B=INK2_MTP=1,INK2_MTP_K=7,INK2_MTP_ADAPT=0 [--ntok 256]
An arm's EXE=<path> runs that engine instead of --exe (A/B of two builds); each process's GPU memory
in use after its requests is recorded (vram_mib).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time

READY = b"\x01\x01READY\x01\x01"
EFFORT0 = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
PROMPTS = {
    "code": "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals, "
            "with type hints, a docstring and three doctest examples. Then write the same function in C.",
    "chat": "I am planning a weekend trip to the mountains in late autumn. What should I pack, and how "
            "should I plan the days if the weather turns bad? Answer in a few paragraphs.",
}


def render(text):   # openai_server.render_chat_inkling2 with thinking off
    return EFFORT0 + "<|message_user|><|content_text|>" + text + "<|end_message|><|message_model|><|content_text|>"


class Engine:
    def __init__(self, exe, env):
        self.p = subprocess.Popen([exe, "8"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE)
        self.err = []
        self.t = threading.Thread(target=lambda: [self.err.append(l) for l in iter(self.p.stderr.readline, b"")],
                                  daemon=True)
        self.t.start()
        while True:
            line = self.p.stdout.readline()
            if not line:
                self.t.join(10)
                sys.exit("engine left before READY:\n" + self.stderr()[-3000:])
            if READY in line:
                return

    def stderr(self):
        return b"".join(self.err).decode(errors="replace")

    def run(self, rid, text, ntok, temp):
        body = text.encode()
        self.p.stdin.write(b"SUBMIT %s 0 %d %d %g 1\n" % (rid.encode(), len(body), ntok, temp) + body + b"\n")
        self.p.stdin.flush()
        out, t_first, frames = b"", None, 0
        done = err = None
        t_end = 0.0
        while done is None and err is None:
            line = self.p.stdout.readline()
            if not line:
                sys.exit("engine left mid-request:\n" + self.stderr()[-3000:])
            f = line.rstrip(b"\n").split(b" ")
            if f[0] == b"DATA":
                n = int(f[2])
                out += self.p.stdout.read(n + 1)[:n]
                frames += 1
                if t_first is None:
                    t_first = time.perf_counter()
            elif f[0] == b"DONE":
                done = [x.decode() for x in f[3:]]
                t_end = time.perf_counter()
            elif f[0] == b"ERROR":
                err = b" ".join(f[2:]).decode()
        if err:
            return {"error": err}
        prof_line = self.p.stdout.readline().split()   # PROF dt np gen fill shared expert attn 0 forwards
        gen = int(done[0])
        fwd = int(prof_line[9]) if len(prof_line) > 9 and prof_line[0] == b"PROF" else 0
        dt = t_end - t_first if t_first else 0.0
        return {"gen": gen, "tps": (gen - 1) / dt if dt > 0 and gen > 1 else 0.0, "engine_tps": float(done[1]),
                "tok_per_fwd": gen / fwd if fwd else 0.0, "text": out.decode(errors="replace")}

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(120)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.t.join(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True, help="path to inkling binary")
    ap.add_argument("--model", required=True, help="path to Inkling-2 snapshot directory (SNAP)")
    ap.add_argument("--kv-slots", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--arm", action="append", default=[], help="NAME=VAR=VAL,VAR=VAL")
    ap.add_argument("--order", default="ABBAABBA")
    ap.add_argument("--ntok", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--prompts", default="code,chat")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = dict(os.environ)
    base.update(SNAP=a.model, SERVE="1", SERVE_BATCH="1", KV_SLOTS=str(a.kv_slots),
                CTX_MAX=str(a.ctx), SEED="1")
    arms = {}
    for s in a.arm:
        name, _, rest = s.partition("=")
        arms[name] = dict(kv.split("=", 1) for kv in rest.split(",") if kv)
    if not arms:
        sys.exit("at least one --arm NAME=VAR=VAL,... is required")
    prompts = a.prompts.split(",")
    temps = (0.0, a.temp) if a.temp > 0 else (0.0,)   # --temp 0: greedy only
    results = []
    for i, arm in enumerate(a.order):
        env = dict(base)
        env.update(arms[arm])
        t0 = time.perf_counter()
        e = Engine(env.pop("EXE", a.exe), env)
        load = time.perf_counter() - t0
        e.run("w", render(PROMPTS["code"]), 32, 0.0)
        for p in prompts:
            for temp in temps:
                r = e.run("%d%s%s" % (i, p, temp), render(PROMPTS[p]), a.ntok, temp)
                r.update(arm=arm, run=i, prompt=p, temp=temp)
                results.append(r)
                print("%s run%d %-4s T=%.1f  %6.1f tok/s  %4.2f tok/fwd  gen %s%s" %
                      (arm, i, p, temp, r.get("tps", 0), r.get("tok_per_fwd", 0), r.get("gen"),
                       "  ERROR " + r["error"] if "error" in r else ""), flush=True)
        try:
            vram = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True, timeout=30).stdout.split()[0])
        except Exception:
            vram = 0
        e.close()
        err = e.stderr()
        spec = [ln for ln in err.splitlines() if "INK2_MTP" in ln or "INK2_LOOKUP" in ln or "dflash" in ln.lower() or "graph" in ln.lower()]
        for ln in spec:
            print("   |", ln[:220])
        print("   | GPU memory in use: %d MiB" % vram)
        results.append({"arm": arm, "run": i, "load_s": load, "vram_mib": vram, "spec_lines": spec, "stderr_tail": err[-4000:]})
    print("\nmedian decode tok/s (runs):")
    for p in prompts:
        for temp in temps:
            row = []
            for arm in sorted(arms):
                v = [r["tps"] for r in results if r.get("arm") == arm and r.get("prompt") == p and r.get("temp") == temp and "tps" in r]
                f = [r["tok_per_fwd"] for r in results if r.get("arm") == arm and r.get("prompt") == p and r.get("temp") == temp and "tps" in r]
                row.append("%s %.1f (%s; %.2f tok/fwd)" % (arm, statistics.median(v), " ".join("%.1f" % x for x in v), statistics.median(f)) if v else arm + " -")
            print("  %-4s T=%.1f  %s" % (p, temp, "   ".join(row)))
    for p in prompts:   # greedy output identical across arms and runs?
        texts = {(r["arm"], r["run"]): r["text"] for r in results if r.get("prompt") == p and r.get("temp") == 0.0 and "text" in r}
        same = len(set(texts.values())) == 1
        print("  greedy %s: %s" % (p, "identical across all runs" if same else "DIFFERS: " + str({k: len(v) for k, v in texts.items()})))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
