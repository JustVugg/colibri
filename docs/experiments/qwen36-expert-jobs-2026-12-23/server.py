#!/usr/bin/env python3
"""server.py <rounds> <model> <cap> <words> <asks> <threads,threads> <arm=dir[:VAR=val...]> ...: several prompts to one process.

Each run starts the engine in serve mode, sends <asks> different prompts of <words> words, one token of answer each, and prints
the engine's own PROF line of every turn: wall, disk, MoE, attention, head (seconds), and the hit rate. The first prompt meets an
empty expert cache; with a slot for every expert (cap 256) the later ones find almost all of them there: that is the step with
nothing to read. Arms alternate; the answers must be the same in every arm (their hash is printed).

From the repository's root, its docs are the prompts; what gave server.txt, with two built trees:

  server.py 4 <model> 256 450 4 4 jobs=<this>/c off=<this>/c:Q36_EXPERT_JOBS=0 dev=<dev>/c dev0=<dev>/c:Q36_EXPERT_JOBS=0
"""
import hashlib
import os
import re
import statistics as st
import subprocess
import sys
import threading
import time

rounds, model, cap, words, asks = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
threads = sys.argv[6].split(",")
arms = {}
for a in sys.argv[7:]:
    name, rest = a.split("=", 1)
    d, *env = rest.split(":")
    arms[name] = (d, dict(e.split("=", 1) for e in env))
text = " ".join(open("docs/" + n, encoding="utf-8").read() for n in ("speculative.md", "qwen36.md", "tuning.md", "vulkan.md")).split()
prompts = [" ".join(text[i * words:(i + 1) * words]).encode() for i in range(asks)]
assert all(len(p.split()) == words for p in prompts), "the text is too short for that many prompts"


def run(arm, t):
    d, extra = arms[arm]
    env = dict(os.environ, SNAP=model, SERVE="1", COLI_TEMP="0", COLI_LOOKUP="0", COLI_KV_PREFIX="0", Q36_MAXT="8192",
               OMP_NUM_THREADS=t, **extra)
    p = subprocess.Popen(["./qwen36", cap, "4"], cwd=d, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    err = []
    pump = threading.Thread(target=lambda: err.extend(iter(p.stderr.readline, b"")), daemon=True)
    pump.start()
    while True:
        line = p.stdout.readline()
        if not line:
            raise SystemExit("no READY: " + b"".join(err)[-800:].decode(errors="replace"))
        if b"\x01\x01READY\x01\x01" in line:
            break
    out, h = [], hashlib.sha256()
    for i, q in enumerate(prompts):
        t0, first = time.perf_counter(), None   # the engine's PROF line covers the decode only: the clock is ours
        p.stdin.write(b"SUBMIT %d 0 %d 1 0 1\n" % (i, len(q)) + q + b"\n")
        p.stdin.flush()
        prof = None
        while True:
            line = p.stdout.readline()
            if not line:
                raise SystemExit("closed: " + b"".join(err)[-800:].decode(errors="replace"))
            f = line.split()
            if not f:
                continue
            if f[0] in (b"DATA", b"DONE") and first is None:
                first = time.perf_counter() - t0
            if f[0] == b"DATA":
                h.update(p.stdout.read(int(f[2])))
                p.stdout.readline()
            elif f[0] == b"PROF":
                prof = [float(x) for x in f[1:]]
            elif f[0] == b"ERROR":
                raise SystemExit(line.decode())
            elif f[0] == b"DONE":
                out.append((first, prof[3], prof[5], prof[6], prof[7], int(prof[1]), float(re.sub(rb"[^0-9.]", b"", f[5]))))
                break
    mem = {k: int(v) / 1048576 for k, v in re.findall(r"(VmHWM|VmRSS):\s*(\d+)", open("/proc/%d/status" % p.pid).read())}
    p.stdin.close()
    p.wait()
    return out, "%s RSS %.2f GiB, peak %.2f" % (h.hexdigest()[:8], mem["VmRSS"], mem["VmHWM"])


run(next(iter(arms)), threads[0])
res = {}
print(open("/proc/loadavg").read().strip())
for k in range(rounds):
    for t in threads:
        order = list(arms)
        order = order[k % len(order):] + order[:k % len(order)]
        for a in order:
            o, sha = run(a, t)
            res.setdefault((t, a), []).append(o)
            print("round %d threads %s %-6s" % (k + 1, t, a), " | ".join("%.3f s (disk %.3f moe %.3f attn %.3f) %d tok hit %.1f" % (x[0], x[1], x[2], x[3], x[5], x[6]) for x in o), sha, flush=True)
print(open("/proc/loadavg").read().strip())
print("\nmedians, seconds a prompt (the first with an empty cache)")
for (t, a), v in sorted(res.items()):
    print("threads %s %-6s" % (t, a), " | ".join("%.3f" % st.median(r[i][0] for r in v) for i in range(asks)),
          "  MoE and disk:", " | ".join("%.3f" % st.median(r[i][1] + r[i][2] for r in v) for i in range(asks)))
