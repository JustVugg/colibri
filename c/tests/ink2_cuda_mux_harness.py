#!/usr/bin/env python3
"""KV_SLOTS on Inkling-2's CUDA chain (inkling2_cuchain.h), end to end over the SERVE protocol.

With KV_SLOTS>1 the chain keeps every slot's K/V on the card alone, packed Q8: the host holds
none, so a step the chain declines has no CPU step to fall to. The cases, on the tiny numpy
snapshot (tests/ink2_tiny_np.py; a few hundred KiB of device memory):

  mux        three requests decoded at once give the text each gives alone on its slot, and the
             engine's report shows multiplexed steps of more than one row
  chain2     COLI_CUDA_CHAIN=2 (prompts only) with KV_SLOTS: the chain decodes too (it used to
             fall to the CPU's step with no K/V there: an access violation)
  decline    INK2_CC_STEP_FAULT declines a prompt chunk, then a decode step: that request ends
             with ERROR DEVICE_REFUSED and the next one on the same slot is served
  admission  INK2_CC_SLOT_FAULT stops a slot's K/V at 2048 tokens, as a full card does: a prompt
             past it is refused before it is accepted (CONTEXT_EXCEEDED with its slot, tokens
             and capacity), a short prompt asking for more is clamped to the slot's reach, and
             the engine says at its start what a slot can reach
  mtp        INK2_MTP with a random drafter (ink2_tiny_np.add_mtp) on a slot alone: the verify's graphed rows,
             the device's tokens and the one-copy rollback give the text INK2_MTP=0 gives
  dflash     INK2_DFLASH with a random DFlash2 drafter (ink2_tiny_np.add_dflash), the same steps: the text
             without a drafter
  evict      INK2_KV_POOL=0, INK2_CC_SLOTS_MIB leaves room for one slot's K/V: an idle slot gives its
             K/V back to another slot's request and its own next request reads its prompt anew; a
             slot with a request on it keeps them, the other is refused at capacity=0, which the
             gateway answers 429 (busy), not 400
  park       the same card with the shared K/V pool (default): the idle slot's K/V goes to host RAM and
             comes back for its next request, which reuses its prompt and gives the text it gives with
             room for both slots; two requests that both outgrow the card: the newer pauses (its K/V
             parked), the older grows through host RAM and is served whole, then the paused one comes
             back and is served whole with the text it gives alone; with INK2_KV_WAIT_MS=1 the paused one
             ends early (finish length) instead
  pool       the pool against INK2_KV_POOL=0: the same text for three requests at once and for one that
             grows its K/V mid-answer (2048 -> 4096 tokens); and a slot past the card's reach is not
             clamped at its start but ends (finish length) where its K/V cannot grow

usage: ink2_cuda_mux_harness.py <inkling binary> <tiny snapshot> [case,case...]      (make cuda-ink2-mux-check)
The binary is a CUDA build with its backend beside it. Exit 2: no CUDA chain on this machine.
"""
import os
import re
import subprocess
import sys
import threading

import ink2_tiny_np as tiny

READY = b"\x01\x01READY\x01\x01"
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def prompt(n, shift=0):
    return "".join(LETTERS[(i * 7 + shift) % 26] for i in range(n))


def slot_mib(tokens, drafter=False):
    """A slot's packed Q8 K/V at `tokens` tokens (ink2cc_slot_bytes): int8 rows and a scale a row, K and V."""
    def a128(n):
        return (n + 127) // 128 * 128
    # with a drafter a sliding layer's ring keeps CC_MOE_FRAME_ROWS (8) spare rows for a verify's frame (ink2cc_slot_cap)
    spare = 8 if drafter else 0
    rows = [tiny.KV * (min(tiny.WIN + spare, tokens) if i in tiny.LOCAL and tiny.WIN < tokens else tokens) for i in range(tiny.L)]
    return sum(2 * (a128(r * tiny.HD) + a128(r * 4)) for r in rows) / 1048576.0


class Session:
    def __init__(self, engine, snap, **extra):
        env = dict(os.environ, SNAP=snap, SERVE="1", COLI_VULKAN="0", COLI_CUDA="1", COLI_CUDA_CHAIN="1",
                   PIN="0", SEED="1", COLI_PREFIX_STORE="0")
        env.update(extra)
        self.p = subprocess.Popen([engine, "8"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE)
        self.err = []
        self.t = threading.Thread(target=lambda: [self.err.append(l) for l in iter(self.p.stderr.readline, b"")],
                                  daemon=True)
        self.t.start()
        while True:
            line = self.p.stdout.readline()
            if not line:
                self.t.join(10)
                print(self.stderr()[-3000:])
                sys.exit("FAIL: the engine left before READY")
            if READY in line:
                break

    def stderr(self):
        return b"".join(self.err).decode(errors="replace")

    def submit(self, rid, slot, text, max_tokens):
        body = text.encode()
        self.p.stdin.write(b"SUBMIT %s %d %d %d 0 1\n" % (rid.encode(), slot, len(body), max_tokens) + body + b"\n")
        self.p.stdin.flush()

    def collect(self, ids):
        """The frames of the requests `ids` until each ended: {id: {text, frames, accept, done, error}}."""
        out = {i: {"text": b"", "frames": 0, "accept": None, "done": None, "error": None} for i in ids}
        left = set(ids)
        while left:
            line = self.p.stdout.readline()
            if not line:
                self.t.join(10)
                print(self.stderr()[-3000:])
                sys.exit("FAIL: the engine left with requests open (exit %s): %s" % (self.p.wait(), sorted(left)))
            f = line.rstrip(b"\n").split(b" ")
            rid = f[1].decode() if len(f) > 1 else ""
            if f[0] == b"DATA":
                n = int(f[2])
                out[rid]["text"] += self.p.stdout.read(n + 1)[:n]
                out[rid]["frames"] += 1
            elif f[0] == b"ACCEPT":
                out[rid]["accept"] = int(f[2])
            elif f[0] == b"PREFILL":
                out[rid]["reuse"] = int(f[3])
            elif f[0] == b"DONE":
                out[rid]["done"] = [x.decode() for x in f[3:]]   # tokens, tok/s, hit %, rss, prompt, limited
                left.discard(rid)
            elif f[0] == b"ERROR":
                out[rid]["error"] = b" ".join(f[2:]).decode()
                left.discard(rid)
        return out

    def close(self):
        self.p.stdin.close()
        self.p.stdout.read()
        rc = self.p.wait()
        self.t.join(10)
        return rc


fails = 0


def check(ok, what, detail=""):
    global fails
    print("  %s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok or not detail else ": " + str(detail)))
    if not ok:
        fails += 1


def case_mux(engine, snap):
    print("mux: three requests at once against each alone")
    reqs = [("r%d" % i, i, prompt(40 + 13 * i, i), 24) for i in range(3)]
    alone = {}
    for rid, slot, text, n in reqs:
        s = Session(engine, snap, KV_SLOTS="4")
        s.submit(rid, slot, text, n)
        alone[rid] = s.collect([rid])[rid]
        check(s.close() == 0, "%s alone: the engine ends cleanly" % rid)
    s = Session(engine, snap, KV_SLOTS="4")
    for rid, slot, text, n in reqs:
        s.submit(rid, slot, text, n)
    got = s.collect([r[0] for r in reqs])
    rc = s.close()
    err = s.stderr()
    for rid, _, _, n in reqs:
        check(got[rid]["done"] is not None and got[rid]["done"][0] == str(n), "%s decodes its %d tokens" % (rid, n), got[rid])
        check(got[rid]["text"] == alone[rid]["text"], "%s: the text it gives alone" % rid,
              (got[rid]["text"], alone[rid]["text"]))
    m = re.search(r"inkling2 chain: (\d+) forwards \((\d+) mux, (\d+) rows\)", err)
    check(bool(m) and int(m.group(2)) > 0 and int(m.group(3)) > int(m.group(2)),
          "multiplexed steps of more than one row", m.group(0) if m else err[-600:])
    check("multi-slot Q8 KV" in err, "the slots' K/V packed Q8 on the card")
    check(rc == 0, "the engine ends cleanly", rc)


def case_chain2(engine, snap):
    print("chain2: COLI_CUDA_CHAIN=2 with KV_SLOTS")
    s = Session(engine, snap, KV_SLOTS="2", COLI_CUDA_CHAIN="2")
    s.submit("a", 0, prompt(8), 6)
    s.submit("b", 1, prompt(8, 3), 6)
    got = s.collect(["a", "b"])
    rc = s.close()
    check(all(got[r]["done"] and got[r]["done"][0] == "6" for r in got), "both requests decode", got)
    check("the chain decodes too" in s.stderr(), "the engine says the chain decodes too")
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))


def case_decline(engine, snap):
    s = Session(engine, snap, KV_SLOTS="2")
    s.submit("ref", 0, prompt(30), 12)
    ref = s.collect(["ref"])["ref"]["text"]
    s.close()
    # one request at a time: step 1 is its prompt's chunk, steps 2.. its decode steps
    for fault, what, sent in ((1, "a prompt chunk", 0), (4, "a decode step", 3)):
        print("decline: the chain declines %s (INK2_CC_STEP_FAULT=%d)" % (what, fault))
        s = Session(engine, snap, KV_SLOTS="2", INK2_CC_STEP_FAULT=str(fault))
        s.submit("x", 0, prompt(30), 12)
        x = s.collect(["x"])["x"]
        check(x["error"] is not None and x["error"].startswith("DEVICE_REFUSED slot=0 ") and "INK2_CC_STEP_FAULT" in x["error"],
              "the request ends with DEVICE_REFUSED and the chain's reason", x)
        check(x["frames"] == sent and ref.startswith(x["text"]), "the tokens sent before the step: %d" % sent, x)
        s.submit("y", 0, prompt(30), 12)   # the slot's state after the refusal: the same prompt goes on from it
        s.submit("z", 1, prompt(22, 5), 12)
        got = s.collect(["y", "z"])
        check(all(got[r]["done"] and got[r]["done"][0] == "12" for r in got), "the next requests are served, the same slot too", got)
        check(got["y"]["text"] == ref, "the refused slot's next request gives the text of a slot never refused",
              (got["y"]["text"], ref))
        rc = s.close()
        check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))


def case_admission(engine, snap):
    print("admission: a slot's K/V stops at 2048 tokens (INK2_CC_SLOT_FAULT)")
    s = Session(engine, snap, KV_SLOTS="2", INK2_CC_SLOT_FAULT="2048", CTX_MAX="8192", KV_SLOT_CTX="4096", INK2_KV_POOL="0")
    s.submit("big", 1, prompt(3000), 16)
    big = s.collect(["big"])["big"]
    check(big["accept"] is None and big["error"] ==
          "CONTEXT_EXCEEDED prompt_tokens=3000 requested=16 capacity=2040 slot=1 limit=device_memory",
          "a prompt past the slot's reach is refused before it is accepted", big)
    s.submit("clamp", 1, prompt(40), 4000)
    s.submit("other", 0, prompt(25, 2), 10)
    got = s.collect(["clamp", "other"])
    check(got["clamp"]["done"] is not None and got["clamp"]["done"][0] == "2000" and got["clamp"]["done"][5] == "1",
          "a short prompt asking for more is clamped to the reach (2040 - 40 tokens)", got["clamp"]["done"])
    check(got["other"]["done"] is not None and got["other"]["done"][0] == "10", "the other slot is served meanwhile",
          got["other"])
    rc = s.close()
    m = re.search(r"KV_SLOTS=2 keeps every slot's K/V on the card alone.*slot 0 reaches (\d+) of its (\d+) tokens "
                  r"and another slot (\d+) of its (\d+)", s.stderr())
    check(bool(m) and m.groups() == ("2040", "8192", "2040", "4096"), "the start says what a slot can reach",
          m.groups() if m else s.stderr()[-800:])
    m = re.search(r"packed Q8: ([0-9.]+) MiB a slot of 2048 tokens, ([0-9.]+) MiB one at its KV_SLOT_CTX of 4096\)", s.stderr())
    want = ("%.1f" % slot_mib(2048), "%.1f" % slot_mib(4096 + 64))
    check(bool(m) and m.groups() == want, "the start says what a slot takes, short and at its context: %s and %s MiB" % want,
          m.groups() if m else s.stderr()[-800:])
    check("the card's free memory holds no more of this slot's K/V" in s.stderr(), "the clamp names the card")
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))
    check(gateway(big["error"]) == (400, "context_length_exceeded"), "the gateway: a slot short of the prompt is a 400",
          gateway(big["error"]))


def gateway(error):
    """The gateway's answer to an engine ERROR text (openai_server._engine_error): (status, code)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import openai_server
    e = openai_server._engine_error(error.split(" "), error)
    return getattr(e, "status", None), getattr(e, "code", None)


SLOTS3 = dict(KV_SLOTS="3", CTX_MAX="8192", KV_SLOT_CTX="4096", INK2_CC_SLOTS_MIB="3", INK2_KV_POOL="0")


def case_evict(engine, snap):
    # 3 MiB for every slot's K/V: one slot of 4096 tokens (2.08 MiB) leaves less than one of 2048 (1.05)
    print("evict: room for one slot's K/V (INK2_CC_SLOTS_MIB=3), requests on slots 1, 2, 1 in turn")
    s = Session(engine, snap, **SLOTS3)
    s.submit("a", 1, prompt(40), 3000)
    a = s.collect(["a"])["a"]
    s.submit("b", 2, prompt(40, 1), 3000)
    b = s.collect(["b"])["b"]
    s.submit("a2", 1, prompt(40), 3000)
    a2 = s.collect(["a2"])["a2"]
    rc = s.close()
    err = s.stderr()
    check(a["done"] is not None and a["done"][0] == "3000", "slot 1 decodes its 3000 tokens", a["done"] or a)
    check(b["done"] is not None and b["done"][0] == "3000",
          "slot 2 then gets the card, not clamped nor refused", b["done"] or b)
    check("slot 1's K/V (4096 tokens) given back for slot 2" in err, "the idle slot 1 gave its K/V back")
    check(a2["done"] is not None and a2["text"] == a["text"],
          "slot 1's next request, its K/V given back, gives the text of its first", (a2["done"], a2["error"]))
    check("slot 2's K/V (4096 tokens) given back for slot 1" in err, "and slot 2, idle, gave its own back for it")
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))

    print("busy: the same card, slot 2 asks while slot 1's request holds it")
    s = Session(engine, snap, **SLOTS3)
    s.submit("c", 1, prompt(40), 3000)
    s.submit("d", 2, prompt(40, 1), 3000)
    got = s.collect(["c", "d"])
    rc = s.close()
    d = got["d"]
    check(d["accept"] is None and d["error"] ==
          "CONTEXT_EXCEEDED prompt_tokens=40 requested=3000 capacity=0 slot=2 limit=device_memory",
          "a slot with a request on it keeps its K/V: the other is refused at capacity 0", d)
    check(got["c"]["done"] is not None and got["c"]["done"][0] == "3000", "the busy slot is served", got["c"]["done"])
    check(gateway(d["error"]) == (429, "device_busy"), "the gateway answers that refusal busy (429), not a 400",
          gateway(d["error"]))
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))


def park_turns(engine, snap, **extra):
    """Slot 1 reads a prompt of 3000 (its K/V 4096 tokens, 2.08 MiB), slot 2 another, then slot 1 its
    prompt again with 50 more letters: (a2's frames, stderr, exit code)."""
    s = Session(engine, snap, KV_SLOTS="3", CTX_MAX="8192", KV_SLOT_CTX="4096", **extra)
    for rid, slot, text, n in (("a", 1, prompt(3000), 1), ("b", 2, prompt(3000, 1), 1), ("a2", 1, prompt(3050), 200)):
        s.submit(rid, slot, text, n)
        got = s.collect([rid])[rid]
    rc = s.close()
    return got, s.stderr(), rc


def case_park(engine, snap):
    print("park: room for one slot's K/V (INK2_CC_SLOTS_MIB=3), slot 1 parked for slot 2 and back for its next turn")
    roomy, _, _ = park_turns(engine, snap)
    a2, err, rc = park_turns(engine, snap, INK2_CC_SLOTS_MIB="3")
    check("slot 1's K/V (4096 tokens, 2.1 MiB) parked in host RAM" in err, "the idle slot 1's K/V was parked for slot 2")
    check("slot 1's parked K/V (4096 tokens, 2.1 MiB) back on the card" in err, "and came back for its next request")
    check("slot 2's K/V (4096 tokens, 2.1 MiB) parked in host RAM" in err, "slot 2, idle, was parked for it")
    check("given back for slot" not in err and "given back (" not in err, "nothing was given back", err[-1500:])
    check(a2.get("reuse") == 3000 and roomy.get("reuse") == 3000,
          "slot 1's next request reuses its 3000 tokens, as with room for both", (a2.get("reuse"), roomy.get("reuse")))
    check(a2["done"] is not None and a2["done"][0] == "200" and a2["text"] == roomy["text"],
          "and gives the text it gives with room for both slots", (a2["done"], a2["error"]))
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))

    print("pause: slots 1 and 2 both outgrow the card (2048 -> 4096 tokens): the newer pauses, both are served whole")
    alone = Session(engine, snap, KV_SLOTS="3", CTX_MAX="8192", KV_SLOT_CTX="4096")
    alone.submit("d", 2, prompt(40, 1), 3000)
    d_alone = alone.collect(["d"])["d"]
    alone.close()
    s = Session(engine, snap, KV_SLOTS="3", CTX_MAX="8192", KV_SLOT_CTX="4096", INK2_CC_SLOTS_MIB="3")
    s.submit("c", 1, prompt(40), 3000)
    s.submit("d", 2, prompt(40, 1), 3000)
    got = s.collect(["c", "d"])
    rc = s.close()
    err = s.stderr()
    check("d on slot 2 paused at" in err, "the newer request pauses, its K/V parked", err[-2000:])
    check("d on slot 2 resumes at" in err, "and resumes once the card has room")
    check(got["c"]["done"] is not None and got["c"]["done"][0] == "3000", "the older is served whole", got["c"]["done"])
    check(got["d"]["done"] is not None and got["d"]["done"][0] == "3000" and "] max_tokens" not in err,
          "the paused one gets its 3000 tokens, not clamped nor refused", (got["d"]["done"], got["d"]["error"]))
    check(got["d"]["text"] == d_alone["text"], "and the text it gives alone (parked, restored, grown through host RAM)")
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))

    print("pause timeout: INK2_KV_WAIT_MS=1, the paused request ends early (finish length)")
    s = Session(engine, snap, KV_SLOTS="3", CTX_MAX="8192", KV_SLOT_CTX="4096", INK2_CC_SLOTS_MIB="3", INK2_KV_WAIT_MS="1")
    s.submit("e", 1, prompt(40), 3000)
    s.submit("f", 2, prompt(40, 1), 3000)
    got = s.collect(["e", "f"])
    rc = s.close()
    f = got["f"]["done"]
    check(f is not None and int(f[0]) < 3000 and f[5] == "1", "the waiting one ends early at finish length", got["f"])
    check(got["e"]["done"] is not None and got["e"]["done"][0] == "3000", "the running slot is served", got["e"]["done"])
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))


def case_pool(engine, snap):
    print("pool: the same text with INK2_KV_POOL=0 and with the pool")
    reqs = [("r%d" % i, i + 1, prompt(40 + 13 * i, i), 300) for i in range(3)] + [("g", 0, prompt(40, 5), 3000)]
    out = {}
    for pool in ("0", "1"):
        s = Session(engine, snap, KV_SLOTS="4", CTX_MAX="8192", KV_SLOT_CTX="4096", INK2_KV_POOL=pool)
        for rid, slot, text, n in reqs:
            s.submit(rid, slot, text, n)
        out[pool] = s.collect([r[0] for r in reqs])
        check(s.close() == 0, "INK2_KV_POOL=%s: the engine ends cleanly" % pool)
        if pool == "1":
            check("the slots share one K/V pool" in s.stderr(), "the start says the slots share one K/V pool")
    for rid, _, _, n in reqs:
        a, b = out["0"][rid], out["1"][rid]
        check(a["done"] is not None and b["done"] is not None and a["done"][0] == b["done"][0] == str(n),
              "%s decodes its %d tokens both ways" % (rid, n), (a["done"], b["done"]))
        check(a["text"] == b["text"], "%s: the same text with the pool%s" % (rid, " (its K/V grown mid-answer)" if n > 2000 else ""))

    print("pool reach: a slot whose K/V stops at 2048 tokens (INK2_CC_SLOT_FAULT) is not clamped at its start")
    s = Session(engine, snap, KV_SLOTS="2", INK2_CC_SLOT_FAULT="2048", CTX_MAX="8192", KV_SLOT_CTX="4096")
    s.submit("big", 1, prompt(3000), 16)
    big = s.collect(["big"])["big"]
    check(big["error"] == "CONTEXT_EXCEEDED prompt_tokens=3000 requested=16 capacity=2040 slot=1 limit=device_memory",
          "a prompt past the slot's reach is still refused before it is accepted", big)
    s.submit("long", 1, prompt(40), 4000)
    s.submit("other", 0, prompt(25, 2), 10)
    got = s.collect(["long", "other"])
    rc = s.close()
    err = s.stderr()
    d = got["long"]["done"]
    check("] max_tokens" not in err, "nothing clamped at its start", err[-1500:])
    check(d is not None and d[5] == "1" and 1900 <= int(d[0]) < 2000,
          "it ends at finish length where its K/V cannot grow (2048 tokens less the step's rows)", d)
    check("long on slot 1 ends at" in err, "the engine says why it ended")
    check(got["other"]["done"] is not None and got["other"]["done"][0] == "10", "the other slot is served", got["other"])
    check(rc == 0, "the engine ends cleanly", "exit %#x" % (rc & 0xffffffff))


def case_mtp(engine, snap):
    print("mtp: INK2_MTP on a slot alone (the verify graph, the device's tokens, the one-copy rollback) gives the plain text")
    msnap = snap + "_mtp"
    tiny.build(msnap)
    tiny.add_mtp(msnap)
    # past position 128 (where the verify takes over), a random prompt and one that repeats (the lookup's drafts
    # are kept there, so a step keeps some rows and rolls the others back)
    reqs = [("m0", prompt(150, 1), 120), ("m1", (prompt(13, 5) * 12)[:156], 120)]
    out = {}
    for arm, env in (("plain", dict(INK2_MTP="0")), ("mtp", dict(INK2_MTP="1", INK2_MTP_K="3", INK2_MTP_ADAPT="0"))):
        s = Session(engine, msnap, KV_SLOTS="2", **env)
        for rid, text, n in reqs:
            s.submit(rid, 0, text, n)
            out[(arm, rid)] = s.collect([rid])[rid]
        rc = s.close()
        out[arm] = s.stderr()
        check(rc == 0, "%s: the engine ends cleanly" % arm, "exit %#x" % (rc & 0xffffffff))
    for rid, _, n in reqs:
        check(out[("mtp", rid)]["done"] is not None and out[("mtp", rid)]["done"][0] == str(n), "%s decodes its %d tokens" % (rid, n),
              out[("mtp", rid)])
        check(out[("mtp", rid)]["text"] == out[("plain", rid)]["text"], "%s: the plain decode's text" % rid,
              (out[("mtp", rid)]["text"], out[("plain", rid)]["text"]))
    steps = [int(x) for x in re.findall(r"INK2_MTP: (\d+) steps, (?:\d+) of", out["mtp"])]
    kept = [int(x) for x in re.findall(r"INK2_MTP: \d+ steps, (\d+) of", out["mtp"])]
    check(len(steps) == 2 and min(steps) > 0, "the drafter stepped on both requests", steps or out["mtp"][-800:])
    check(sum(kept) > 0, "some drafts kept (a rollback past row 0)", kept)
    rb = [int(x) for x in re.findall(r"(\d+) rollbacks", out["mtp"])]
    check(sum(rb) > 0, "rejected rows rolled back", rb)
    # the rollbacks count on the old path too: the steps must have gone through ink2cc_verify
    vg = [(int(a), int(b)) for a, b in re.findall(r"(\d+) steps through the verify graph \(a decode step's bits\), (\d+) the other way", out["mtp"])]
    check(len(vg) == 2 and min(g for g, _ in vg) > 0 and sum(o for _, o in vg) == 0, "every step through the verify graph", vg)


def case_dflash(engine, snap):
    print("dflash: INK2_DFLASH on a slot alone (its taps in the verify graph, the blocks, the rollback) gives the plain text")
    dsnap = snap + "_dflash"
    tiny.build(dsnap)
    ddir = tiny.add_dflash(dsnap)
    # as case_mtp: past position 128 (the verify), a random prompt and one that repeats (the lookup's kept drafts)
    reqs = [("d0", prompt(150, 1), 120), ("d1", (prompt(13, 5) * 12)[:156], 120)]
    out = {}
    for arm, env in (("plain", {}), ("dflash", dict(INK2_DFLASH=ddir, INK2_DFLASH_K="3", INK2_MTP_ADAPT="0"))):
        s = Session(engine, dsnap, KV_SLOTS="2", **env)
        for rid, text, n in reqs:
            s.submit(rid, 0, text, n)
            out[(arm, rid)] = s.collect([rid])[rid]
        rc = s.close()
        out[arm] = s.stderr()
        check(rc == 0, "%s: the engine ends cleanly" % arm, "exit %#x" % (rc & 0xffffffff))
    err = out["dflash"]
    check("INK2_DFLASH: the drafter on the chain, taps 0 1 2 4 (final norm), blocks of 4, 3 drafts a step" in err, "the drafter loads",
          err[-1500:])
    for rid, _, n in reqs:
        check(out[("dflash", rid)]["done"] is not None and out[("dflash", rid)]["done"][0] == str(n),
              "%s decodes its %d tokens" % (rid, n), out[("dflash", rid)])
        check(out[("dflash", rid)]["text"] == out[("plain", rid)]["text"], "%s: the plain decode's text" % rid,
              (out[("dflash", rid)]["text"], out[("plain", rid)]["text"]))
    steps = [int(x) for x in re.findall(r"INK2_MTP: (\d+) steps, (?:\d+) of", err)]
    check(len(steps) == 2 and min(steps) > 0, "the drafter stepped on both requests", steps or err[-800:])
    blocks = [int(x) for x in re.findall(r"\[dflash\] (\d+) blocks", err)]
    check(len(blocks) == 2 and min(blocks) > 0, "DFlash2's blocks drafted on both", blocks or err[-800:])
    rb = [int(x) for x in re.findall(r"(\d+) rollbacks", err)]
    check(sum(rb) > 0, "rejected rows rolled back", rb)
    vg = [(int(a), int(b)) for a, b in re.findall(r"(\d+) steps through the verify graph \(a decode step's bits\), (\d+) the other way", err)]
    check(len(vg) == 2 and min(g for g, _ in vg) > 0 and sum(o for _, o in vg) == 0, "every step through the verify graph", vg)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    engine, snap = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    probe = Session(engine, snap, KV_SLOTS="2")
    probe.close()
    if "dense chain on, KV_SLOTS batched Q8 KV" not in probe.stderr():
        print(probe.stderr()[-1500:])
        print("cuda-ink2-mux-check: no CUDA chain with the multi-slot ops on this machine")
        sys.exit(2)
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None   # a few cases by name: mux,mtp
    for name in ("mux", "chain2", "decline", "admission", "evict", "park", "pool", "mtp", "dflash"):
        if not only or name in only:
            globals()["case_" + name](engine, snap)
    print("cuda-ink2-mux-check: %s" % ("%d FAILED" % fails if fails else "all passed"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
