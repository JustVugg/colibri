#!/usr/bin/env python3
"""coli speedtest: how fast this machine runs the model a local coli serve has loaded,
measured the same way on every machine, and a report to paste into a performance issue.

The report carries the hardware, the model, the settings and the numbers, and nothing
that names the machine or its owner: no host or user name, no path, no address, no
serial number, and no chat text (the prompts are fixed and built in). Settings are the
engine variables whose values are numbers or on/off switches, so a path, a key or an
address cannot get in. Nothing is sent anywhere: the user copies the text, or opens the
pre-filled issue and submits it themselves.

`coli speedtest` and the chat page's /benchmark both call run() against a server on
this machine, then render() and issue_url()."""
import ipaddress
import json
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
ISSUE_NEW = "https://github.com/JustVugg/colibri/issues/new"
SCHEMA = 1

WRITE_PROMPT = ("Write a long, detailed essay on the history of the printing press, from "
                "woodblock and movable type in China and Korea to Gutenberg and the spread "
                "of print across Europe. Use several paragraphs.")
READ_QUESTION = "Summarize the notes above in one paragraph."
# Deterministic filler for the long prompts: the same words in the same order on every
# machine, varied enough to tokenize like prose rather than like one repeated line.
_WORDS = ("the of and to in is was for on that with as by at from it an be this are or "
          "which have had not but were they their one all has more been when there can "
          "into its time only new some could these two may first then than other would "
          "about over after most where also many water light paper metal press print "
          "letter type block ink page book city river trade guild master worker market "
          "church school year century king law war ship road stone wood iron copper silver "
          "gold grain salt cloth wool linen color sound voice word number line rule order "
          "change cost price value early late small large long short slow fast high low").split()

# Engine settings worth reporting: the families' own prefixes plus a few shared knobs.
# ponytail: a name list, not coli_env.h (releases do not ship it); unprefixed engine
# knobs (HOT, WIDE, ...) are left out until someone needs them in a report.
_KNOB_PREFIXES = ("COLI_", "CUDA_", "Q36_", "Q38_", "QWEN_", "V4_", "V41_", "DSV4_", "DSV41_",
                  "K3_", "INK_", "INK2_", "GLM53_", "MIMO_", "OLMOE_", "VK_")
_KNOB_NAMES = {"RAM_GB", "KV_SLOTS", "OMP_NUM_THREADS", "CTX", "CTX_MAX"}
_KNOB_PRIVATE = {"KEY", "TOKEN", "SECRET", "PASS", "PASSWORD", "AUTH", "USER", "HOST", "ADDR", "ADDRESS",
                 "PORT", "URL", "PATH", "DIR", "HOME", "FILE", "MODEL", "ID", "NAME"}
_KNOB_VALUE = re.compile(r"-?\d+(\.\d+)?[a-z%]{0,2}|\d+(,\d+)+|on|off|true|false|auto|yes|no", re.I)


def public_knobs(environ):
    """The engine variables a report may show: known families, harmless names, and only
    number or switch values (an IP address has more than one dot and does not match)."""
    return {name: value for name, value in sorted(environ.items())
            if (name.startswith(_KNOB_PREFIXES) or name in _KNOB_NAMES)
            and not _KNOB_PRIVATE.intersection(name.split("_")) and len(value) <= 24
            and _KNOB_VALUE.fullmatch(value.strip())}


def model_summary(model_dir):
    """The model's name, its weights' format and their size on disk, or None. A linked GGUF
    import keeps the file elsewhere: its size counts, its path is never returned."""
    try:
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as handle:
            gguf = json.load(handle).get("colibri_gguf")
        kind = "gguf" if gguf else "safetensors"
        source = (gguf or {}).get("source")
        files = ([source] if source and os.path.isfile(source) else
                 [os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith("." + kind)])
        if not files:
            return None
        info = {"format": kind, "gb": round(sum(os.path.getsize(f) for f in files) / 1e9, 1)}
    except (OSError, ValueError, AttributeError):
        return None
    try:
        from family_registry import display_for, resolve_model
        info["name"] = display_for(resolve_model(model_dir))[0]
    except Exception:  # a model this tree cannot name is still measured
        pass
    return info


def _ram_speed():
    """Windows reports the modules' speed without admin; elsewhere it needs root (dmidecode)."""
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-CimInstance Win32_PhysicalMemory | "
                              "ForEach-Object { \"$($_.ConfiguredClockSpeed) $($_.SMBIOSMemoryType)\" }"],
                             capture_output=True, text=True, timeout=20).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    speeds = [int(v) for v in out[0::2] if v.isdigit() and int(v) > 0]
    kind = {26: "DDR4", 34: "DDR5", 35: "LPDDR5", 30: "LPDDR4"}.get(int(out[1]) if len(out) > 1 and out[1].isdigit() else 0)
    if not speeds:
        return None
    return f"{kind}-{min(speeds)}" if kind else f"{min(speeds)} MT/s"


def hardware():
    """This machine, from the setup's own probes, without anything that identifies it."""
    import setup_hw
    cpu, mem, osi = setup_hw.detect_cpu(), setup_hw.detect_memory(), setup_hw.detect_os()
    gpus = [{"name": g.get("name"), "vram_gb": round((g.get("total_bytes") or 0) / 2**30, 1),
             "driver": g.get("driver"), "cc": g.get("compute_cap")} for g in setup_hw.detect_nvidia()]
    return {"os": osi.get("pretty_name") or osi.get("platform"),
            "arch": cpu.get("arch"),
            "cpu": re.sub(r"\s*\((R|TM)\)", "", cpu.get("name") or "", flags=re.I) or None, "cores": cpu.get("physical_cores"),
            "threads": cpu.get("logical_cores"), "features": cpu.get("features") or [],
            "ram_gb": round(mem["total"] / 2**30) if mem.get("total") else None,
            "ram_speed": _ram_speed(), "nvidia": gpus}


def colibri_version():
    try:
        from version import __version__ as version
    except ImportError:
        version = "?"
    try:
        commit = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"version": version, "commit": commit}


def filler(words):
    rng = random.Random(1)
    out, sentence = [], []
    for i in range(words):
        sentence.append(rng.choice(_WORDS))
        if len(sentence) >= rng.randint(8, 18):
            out.append(" ".join(sentence).capitalize() + ".")
            sentence = []
        if i and i % 120 == 0:
            out.append(f"\n\nNote {i // 120}.")
    return " ".join(out + sentence)


class Server:
    def __init__(self, base, api_key=None, timeout=900):
        self.base, self.api_key, self.timeout = base.rstrip("/"), api_key, timeout

    def get(self, path):
        req = urllib.request.Request(self.base + path)
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def turn(self, model, text, max_tokens):
        """One streamed chat turn: (prompt tokens, generated tokens, seconds to the first
        token, seconds of writing after it). Thinking counts as written tokens."""
        body = {"model": model, "messages": [{"role": "user", "content": text}],
                "max_tokens": max_tokens, "temperature": 0, "stream": True,
                "stream_options": {"include_usage": True}, "enable_thinking": False}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        start, first, usage, pieces = time.perf_counter(), None, None, 0
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        first = first or time.perf_counter()
                        pieces += 1
        end = time.perf_counter()
        usage = usage or {}
        prompt = usage.get("prompt_tokens") or len(text) // 4
        written = usage.get("completion_tokens") or pieces
        first = first or end
        return prompt, written, first - start, end - first


class _Watch(threading.Thread):
    """Peak VRAM, GPU temperature and the lowest free RAM while the test runs."""
    def __init__(self, server):
        super().__init__(daemon=True)
        self.server, self.stop, self.vram, self.temp, self.ram_free = server, threading.Event(), None, None, None

    def run(self):
        import setup_hw
        while True:
            try:
                gpus = (self.server.get("/health").get("system") or {}).get("gpus") or []
                used = sum(g.get("mem_used_gb") or 0 for g in gpus)
                temps = [g["temp"] for g in gpus if g.get("temp") is not None]
                self.vram = max(self.vram or 0, used) if gpus else self.vram
                self.temp = max([self.temp or 0, *temps]) if temps else self.temp
            except (OSError, ValueError):
                pass
            free = setup_hw.detect_memory().get("available")
            if free:
                self.ram_free = min(self.ram_free or free, free)
            if self.stop.wait(1.0):
                return


def _median_row(name, runs):
    prompt, written, ttft, write = (statistics.median(x) for x in zip(*runs))
    return {"name": name, "runs": len(runs), "prompt_tokens": int(prompt), "tokens": int(written),
            "first_token_s": round(ttft, 2),
            # a short prompt's read speed is mostly overhead: only long prompts report one
            "read_tps": round(prompt / ttft) if ttft > 0 and prompt >= 1000 else None,
            "write_tps": _speed((written - 1) / write) if written > 1 and write > 0 else None}


def _speed(tps):
    return round(tps, 2 if tps < 10 else 1)


def _time_split(turns):
    keys = (("expert_disk_s", "experts from disk"), ("expert_wait_s", "waiting on experts"),
            ("expert_matmul_s", "expert matmuls"), ("attention_s", "attention"),
            ("lm_head_s", "output layer"))
    wall = sum(t.get("wall_s", 0) for t in turns)
    named = sum(t.get(key, 0) for t in turns for key, _ in keys)
    if wall <= 0 or named < 0.05 * wall:   # an engine path that does not time its phases
        return None
    split = {label: round(100 * sum(t.get(key, 0) for t in turns) / wall) for key, label in keys}
    split["other"] = max(0, 100 - sum(split.values()))
    return split


class NotThisMachine(ValueError):
    """run() refused before any request: the server runs on another machine."""


def on_this_machine(base):
    """True when the server at `base` runs on this machine, so the report's hardware is its own: every
    address the host resolves to is loopback, or one this machine can bind (one of its network
    addresses, or 0.0.0.0), as for a serve that coli setup put on one interface. A name that does not
    resolve raises the resolver's OSError."""
    host = urllib.parse.urlparse(base).hostname or ""
    found = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    for family, kind, proto, _, address in found:
        if ipaddress.ip_address(address[0].split("%")[0]).is_loopback:
            continue
        try:
            with socket.socket(family, kind, proto) as probe:
                probe.bind((address[0], 0, *address[2:]))
        except OSError:
            return False
    return bool(found)


def run(base, api_key=None, full=False, load_s=None, progress=print):
    """Run the test against a coli serve on this machine and return the report (plain data)."""
    if not on_this_machine(base):
        raise NotThisMachine(f"{base} is not on this machine, and the report describes this machine's "
                             "hardware: run coli speedtest, or /benchmark in coli chat, on the machine the server runs on")
    server = Server(base, api_key)
    health, models = server.get("/health"), server.get("/v1/models")
    model = (models.get("data") or [{}])[0].get("id")
    context = health.get("context_tokens") or 4096
    report = {"schema": SCHEMA, "mode": "full" if full else "quick", "colibri": colibri_version(),
              "hardware": hardware(),
              "model": {"id": model, "arch": health.get("arch"), **(health.get("model_info") or {}),
                        "context": health.get("context_tokens"), "kv_slots": health.get("kv_slots")},
              "engine": {"hwinfo": health.get("hwinfo"), "tiers": health.get("tiers"),
                         "settings": health.get("knobs") or {}},
              "load_s": round(load_s, 1) if load_s else None, "tests": []}
    watch = _Watch(server)
    watch.start()
    tag = random.Random().randrange(16**6)   # a fresh start each run: no prompt cache hits

    def turn(i, text, tokens):
        return server.turn(model, f"[speedtest {tag:06x}-{i}]\n{text}", tokens)

    try:
        progress("warming up")
        _, written, _, secs = turn(0, WRITE_PROMPT, 16)
        slow = written > 1 and secs > 0 and (written - 1) / secs < 4
        write_tokens, read_words, read_runs = (32, 900, 1) if slow else (128, 3500, 2)
        seq = server.get("/profile").get("seq", 0)
        runs = []
        for i in range(3):
            runs.append(turn(1 + i, WRITE_PROMPT, write_tokens))
            progress(f"short prompt {i + 1}/3: {runs[-1][1]} tokens in {runs[-1][3]:.1f} s")
        report["tests"].append(_median_row("short prompt", runs))
        prof = server.get("/profile")
        report["time_split"] = _time_split(prof.get("turns", [])[-(prof.get("seq", 0) - seq):]
                                           if prof.get("seq", 0) > seq else [])
        answer = 32 if slow else 64

        def read_test(words, count, approx=None):
            text = filler(words) + "\n\n" + READ_QUESTION
            runs = []
            for i in range(count):
                size = runs[0][0] if runs else approx
                progress(f"long prompt {i + 1}/{count}" + (f" (~{size:,} tokens)" if size else ""))
                runs.append(turn(100 + words + i, text, answer))
            report["tests"].append(_median_row(f"{runs[0][0]:,}-token prompt", runs))
            return runs[0][0]

        tokens = read_test(read_words, read_runs)
        if full:   # ~16k and ~32k tokens deep, or as deep as the context holds
            per_word = tokens / read_words
            for target in (16384, 32768):
                target = min(target, context - 1024 - answer)
                if target > 1.5 * tokens:
                    tokens = read_test(int(0.97 * target / per_word), 1, approx=int(0.97 * target))
    finally:
        watch.stop.set()
    report["peak"] = {"vram_gb": watch.vram, "gpu_temp_c": watch.temp,
                      "ram_free_min_gb": round(watch.ram_free / 2**30, 1) if watch.ram_free else None}
    return report


def _fmt(value, unit=""):
    return "–" if value is None else f"{value:,}{unit}"


def _sections(report):
    hw, model, eng, peak = report["hardware"], report["model"], report["engine"], report.get("peak") or {}
    ver = report["colibri"]
    head = (f"colibri {ver['version']}" + (f" ({ver['commit']})" if ver.get("commit") else "")
            + f" · {hw.get('os')} · {hw.get('arch')}")
    cpu = f"CPU: {hw.get('cpu') or 'unknown'} · {_fmt(hw.get('cores'))} cores / {_fmt(hw.get('threads'))} threads"
    if hw.get("features"):
        cpu += " · " + " ".join(hw["features"])
    ram = f"RAM: {_fmt(hw.get('ram_gb'))} GB" + (f" {hw['ram_speed']}" if hw.get("ram_speed") else "")
    if peak.get("ram_free_min_gb") is not None:
        ram += f" · lowest free during the test {peak['ram_free_min_gb']} GB"
    lines = [cpu, ram]
    for g in hw.get("nvidia") or []:
        line = f"GPU: {g['name']} · {g['vram_gb']} GB · driver {g['driver']}"
        if g.get("cc"):
            line += f" · compute {g['cc']}"
        lines.append(line)
    if not hw.get("nvidia") and (eng.get("hwinfo") or {}).get("gpu"):
        lines.append(f"GPU: {eng['hwinfo']['gpu']}")
    if peak.get("vram_gb") is not None:
        lines.append(f"GPU during the test: up to {peak['vram_gb']:.1f} GB used"
                     + (f", up to {peak['gpu_temp_c']:.0f} °C" if peak.get("gpu_temp_c") else ""))
    hardware_text = "\n".join(f"- {x}" for x in lines)

    mline = (f"Model: {model['name']} ({model.get('id')})" if model.get("name") else f"Model: {model.get('id')}")
    mline += f" on the {model.get('arch')} engine"
    if model.get("format"):
        mline += f" · {model['format'].replace('gguf', 'GGUF')} {model['gb']} GB"
    slots = model.get("kv_slots")
    mline += f" · context {_fmt(model.get('context'))}" + (f" · {slots} KV slot{'s' * (slots != 1)}" if slots else "")
    soft = [mline]
    tiers = eng.get("tiers")
    if tiers:
        soft.append(f"Experts: {tiers['vram']:,} on the GPU · {tiers['ram']:,} in RAM · {tiers['disk']:,} on disk")
    settings = eng.get("settings") or {}
    soft.append("Settings set in the environment: " + (" ".join(f"{k}={v}" for k, v in settings.items()) or "none"))
    if report.get("load_s"):
        soft.append(f"Loaded in {report['load_s']:.0f} s")
    software_text = "\n".join(f"- {x}" for x in soft)

    rows = ["| test | runs | prompt | written | first token | read | write |",
            "|---|---|---|---|---|---|---|"]
    for t in report["tests"]:
        rows.append(f"| {t['name']} | {t['runs']} | {t['prompt_tokens']:,} tok | {t['tokens']} tok "
                    f"| {t['first_token_s']} s | {_fmt(t['read_tps'], ' tok/s')} | {_fmt(t['write_tps'], ' tok/s')} |")
    results = "\n".join(rows) + "\n\nMedians of the runs. Read = prompt tokens / time to the first token."
    split = report.get("time_split")
    if split:
        results += ("\n\nWhere the short-prompt time went: "
                    + " · ".join(f"{label} {pct}%" for label, pct in split.items()))
    return head, hardware_text, software_text, results


def render(report):
    """The text to paste: Markdown, readable as plain text too."""
    head, hardware_text, software_text, results = _sections(report)
    return (f"**colibri speedtest** ({report['mode']}) · {head}\n\n{hardware_text}\n{software_text}\n\n"
            f"{results}\n")


def issue_url(report, command="coli speedtest"):
    """A new issue on the Performance report template, its fields filled in. Opening it
    sends nothing: the user reads it and submits it, or closes the tab."""
    head, hardware_text, software_text, results = _sections(report)
    hw, short = report["hardware"], report["tests"][0] if report["tests"] else {}
    gpu = (hw.get("nvidia") or [{}])[0].get("name") or hw.get("cpu") or "?"
    title = (f"[Performance]: {report['model'].get('name') or report['model'].get('id')} · {gpu}"
             + (f" · {short['write_tps']} tok/s" if short.get("write_tps") else ""))
    ver = report["colibri"]
    fields = {"template": "performance_report.yml", "title": title,
              "commit": ver.get("commit") or f"v{ver['version']} (release)",
              "hardware": hardware_text, "software": f"{head}\n{software_text}",
              "command": command, "results": results}
    return ISSUE_NEW + "?" + urllib.parse.urlencode(fields, quote_via=urllib.parse.quote)
