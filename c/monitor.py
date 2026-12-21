"""`colibri monitor`: the model that is serving, live, in six views. 1 Overview (state, speed, memory, requests at a
glance), 2 Requests (the answers in flight and the counters), 3 Speed (the last answers: tokens, time, where the time
went), 4 Memory (RAM, the engine, the graphics cards, the expert tiers), 5 Log (the server's), 6 Connect (what an app
needs). Left and right, Tab or the numbers move between them; c opens the chat on this model, w the chat page in the
browser, s stops it, q leaves the monitor and the model keeps serving. It reads the server's /health and /profile once a second; nothing else.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import screens  # noqa: E402
from screens import BOLD, CYAN, DIM, GREEN, RED, RESET, YELLOW, clip  # noqa: E402

VIEWS = ("Overview", "Requests", "Speed", "Memory", "Log", "Connect")
BARS = "▁▂▃▄▅▆▇█"


def _get(url, key, timeout=2.0):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def spark(values, width=24):
    vals = [v for v in values if v is not None][-width:]
    if not vals:
        return ""
    top = max(vals) or 1.0
    return "".join(BARS[min(7, int(v / top * 7.999))] for v in vals)


def meter(used, total, width=20):
    if not total:
        return ""
    f = max(0.0, min(1.0, used / total))
    n = int(round(f * width))
    color = GREEN if f < 0.75 else (YELLOW if f < 0.9 else RED)
    return color + "█" * n + DIM + "░" * (width - n) + RESET


def turn_speed(t):
    """A finished answer's decode rate: its tokens over its wall time (the prompt's reading included)."""
    n, wall = t.get("completion_tokens") or 0, t.get("wall_s") or 0
    return round(n / wall, 1) if n and wall else None


class Monitor:
    def __init__(self, cfg, key):
        self.cfg = cfg
        self.key = key
        self.base = f"http://127.0.0.1:{cfg['port']}"
        self.page = f"http://127.0.0.1:{int(cfg['port']) + 790}/"
        self.view = 0
        self.health, self.profile, self.model_id = None, None, None
        self.started = time.time()
        self.note = ""
        self.polled = None      # when the server was last read

    def watch(self, stop):
        """Read the server once a second until stop is set. A thread: a server that does not answer holds each request
        up to its timeout (a closed port on localhost takes seconds on Windows), and the keys must not wait for it."""
        while not stop.is_set():
            self.poll()
            self.polled = time.time()
            stop.wait(1.0)

    def poll(self):
        self.health = _get(self.base + "/health", self.key)
        self.profile = _get(self.base + "/profile", self.key) or self.profile
        if self.model_id is None:
            models = _get(self.base + "/v1/models", self.key) or {}
            data = models.get("data") or []
            self.model_id = data[0]["id"] if data else None

    def header(self):
        w = screens.width()
        h = self.health or {}
        state = h.get("status") or ("not answering" if self.polled else "reading")
        tone = GREEN if state == "ok" else RED
        launch = self.cfg.get("launch") or {}
        name = (self.cfg.get("model") or {}).get("name") or self.model_id or "?"
        tabs = "  ".join((f"{BOLD}{CYAN}{n + 1} {v}{RESET}" if n == self.view else f"{DIM}{n + 1} {v}{RESET}")
                         for n, v in enumerate(VIEWS))
        lines = [f"{BOLD}{CYAN}colibri monitor{RESET}   {BOLD}{clip(name, w - 40)}{RESET}   "
                 f"{tone}● {'serving' if state == 'ok' else state}{RESET}  {DIM}{self.cfg.get('backend', '')}"
                 f"{(' · ' + launch.get('access')) if launch.get('access') else ''}{RESET}", tabs, ""]
        return lines

    def overview(self):
        h = self.health or {}
        sch = h.get("scheduler") or {}
        sysd = h.get("system") or {}
        turns = (self.profile or {}).get("turns") or []
        live = h.get("live") or []
        speeds = [turn_speed(t) for t in turns]
        last = next((s for s in reversed(speeds) if s), None)
        out = [f"  address   {self.base}/v1   (chat page: {self.page}, w opens it)"]
        if h.get("context_tokens"):
            out.append(f"  context   {h['context_tokens']:,} tokens   slots {sch.get('active', 0)}/{sch.get('capacity', h.get('kv_slots', 1))} busy"
                       f"   {sch.get('queued', 0)} waiting")
        out.append(f"  answers   {sch.get('completed', 0)} done   {sch.get('failed', 0)} failed   {sch.get('cancelled', 0)} cancelled")
        now = [x for x in live if x.get("state") == "writing"]
        if now:
            out.append(f"  {GREEN}writing{RESET}   {now[0]['tokens']} tokens at {now[0]['tok_s_now']:.1f} tok/s "
                       f"(prompt {now[0]['prompt_tokens']} tokens read in {now[0]['read_s']:.1f} s)")
        elif live:
            out.append(f"  {YELLOW}reading{RESET}   a prompt of {live[0]['prompt_tokens']} tokens, {live[0]['elapsed_s']:g} s so far")
        else:
            out.append(f"  {DIM}idle{RESET}")
        out.append("")
        out.append(f"  speed     {last:g} tok/s on the last answer   {CYAN}{spark(speeds)}{RESET}" if last else
                   "  speed     no answer yet: ask something (c opens the chat)")
        if sysd.get("ram_total_gb"):
            used = sysd["ram_total_gb"] - sysd.get("ram_avail_gb", 0)
            out.append(f"  RAM       {meter(used, sysd['ram_total_gb'])} {used:.1f} of {sysd['ram_total_gb']:.1f} GB"
                       + (f"   engine {sysd['engine_rss_gb']:.1f} GB" if sysd.get("engine_rss_gb") else ""))
        if sysd.get("engine_cpu_pct") is not None:
            out.append(f"  CPU       engine {sysd['engine_cpu_pct']:g}% of one core   load {sysd.get('load1', 0):g}"
                       f" on {sysd.get('cores', 0)} cores")
        for g in sysd.get("gpus") or []:
            out.append(f"  GPU       {meter(g.get('mem_used_gb') or 0, g.get('mem_total_gb') or 0)} "
                       f"{g.get('mem_used_gb') or 0:.1f} of {g.get('mem_total_gb') or 0:.1f} GB   {g.get('util') or 0:g}% busy"
                       f"   {g.get('temp') or 0:g} C   {clip(g.get('name') or '', 30)}")
        return out

    def requests(self):
        h = self.health or {}
        sch = h.get("scheduler") or {}
        out = ["  in flight"]
        live = h.get("live") or []
        if not live:
            out.append(f"  {DIM}  none{RESET}")
        for x in live:
            if x["state"] == "writing":
                out.append(f"    writing  {x['tokens']:>6} tokens  {x['tok_s_now']:>6.1f} tok/s now  {x['tok_s']:>6.1f} average  "
                           f"prompt {x['prompt_tokens']} tokens in {x['read_s']:.1f} s")
            else:
                out.append(f"    reading  a prompt of {x['prompt_tokens']} tokens, {x['elapsed_s']:g} s so far")
        out += ["", "  since the start"]
        for k in ("admitted", "completed", "failed", "rejected", "timed_out", "cancelled"):
            out.append(f"    {k.replace('_', ' '):<10} {sch.get(k, 0)}")
        out.append(f"    queue      {sch.get('queued', 0)} waiting of at most {sch.get('max_queue', 0)},"
                   f" {sch.get('queue_timeout_seconds', 0):g} s each")
        return out

    def speed(self):
        turns = ((self.profile or {}).get("turns") or [])[-(screens.height() - 8):]
        if not turns:
            return ["  no answer yet"]
        out = [f"  {'prompt':>7} {'answer':>7} {'time':>7} {'tok/s':>6}   where the time went"]
        for t in turns:
            wall = t.get("wall_s") or 0
            parts = [("disk", t.get("expert_disk_s")), ("wait", t.get("expert_wait_s")),
                     ("experts", t.get("expert_matmul_s")), ("attention", t.get("attention_s")), ("head", t.get("lm_head_s"))]
            where = "  ".join(f"{n} {100 * v / wall:.0f}%" for n, v in parts if v and wall and v / wall >= 0.05)
            sp = turn_speed(t)
            out.append(f"  {t.get('prompt_tokens', 0):>7} {t.get('completion_tokens', 0):>7} {wall:>6.1f}s "
                       f"{(sp if sp is not None else 0):>6g}   {DIM}{where}{RESET}")
        return out

    def memory(self):
        h = self.health or {}
        sysd = h.get("system") or {}
        out = []
        if sysd.get("ram_total_gb"):
            used = sysd["ram_total_gb"] - sysd.get("ram_avail_gb", 0)
            out.append(f"  RAM      {meter(used, sysd['ram_total_gb'], 30)} {used:.1f} of {sysd['ram_total_gb']:.1f} GB used,"
                       f" {sysd.get('ram_avail_gb', 0):.1f} GB free")
        if sysd.get("engine_rss_gb"):
            out.append(f"  engine   {sysd['engine_rss_gb']:.1f} GB resident, {sysd.get('engine_threads', 0)} threads")
        for g in sysd.get("gpus") or []:
            out.append(f"  {clip(g.get('name') or 'GPU', 30)}")
            out.append(f"           {meter(g.get('mem_used_gb') or 0, g.get('mem_total_gb') or 0, 30)} "
                       f"{g.get('mem_used_gb') or 0:.1f} of {g.get('mem_total_gb') or 0:.1f} GB   {g.get('util') or 0:g}% busy   "
                       f"{g.get('power_w') or 0:g} of {g.get('power_max_w') or 0:g} W")
        tiers = h.get("tiers")
        if tiers:
            out += ["", "  where the weights are"]
            for line in (json.dumps(tiers, indent=1) if not isinstance(tiers, str) else tiers).splitlines()[:12]:
                out.append("    " + clip(line, screens.width() - 6))
        return out or ["  the server gives no memory figures here"]

    def log(self):
        import setup_flow
        path = setup_flow.log_path("serve")
        try:
            text = setup_flow.tail_file(path, screens.height() - 7)
        except Exception:
            text = ""
        w = screens.width()
        return [f"  {DIM}{path}{RESET}"] + ["  " + clip(l, w - 3) for l in (text or "(empty)").splitlines()]

    def connect(self):
        launch = self.cfg.get("launch") or {}
        key = self.key
        shown = (key[:10] + "…") if key else "none"
        return [f"  OpenAI API      {self.base}/v1", f"  Anthropic API   {self.base}",
                f"  chat page       {self.page}   (w opens it in the browser)",
                f"  model           {self.model_id or '?'}", f"  key             {shown}   (colibri key prints it)",
                f"  access          {launch.get('access', 'local')}", "",
                "  colibri connect              the apps and what each needs",
                "  colibri connect opencode --write   writes opencode's settings (also pi, claude-code, codex, aider, ...)"]

    def draw(self):
        body = [self.overview, self.requests, self.speed, self.memory, self.log, self.connect][self.view]()
        lines = self.header() + body
        room = screens.height() - 2
        lines = lines[:room - 1] + [""] * max(0, room - 1 - len(lines))
        # one row, clipped to the width: a note (what w did, the stop question) takes the hint's place
        text = self.note or "←→ views   c chat   w chat in the browser   s stop the model   q leave (the model keeps serving)"
        lines.append((YELLOW if self.note else DIM) + clip(text, screens.width() - 1) + RESET)
        screens.draw(lines)


def browser(url):
    """Ask this computer's browser to open url; True when one was asked. Never a text browser in this terminal (the
    monitor holds it): a Linux without a display only shows the address."""
    quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if os.name == "nt":
            os.startfile(url)
            return True
        if sys.platform == "darwin":
            return subprocess.call(["open", url], **quiet) == 0
        if "microsoft" in platform.release().lower():          # WSL: the Windows browser
            for cmd in (["wslview", url], ["cmd.exe", "/c", "start", "", url]):
                if shutil.which(cmd[0]):
                    return subprocess.call(cmd, cwd="/", **quiet) == 0
            return False
        if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", url], start_new_session=True, **quiet)
            return True
    except OSError:
        pass
    return False


def open_page(url, opener=browser):
    """w in the monitor: the chat page in the browser; what happened, for the monitor's last row."""
    import socket
    port = int(url.rsplit(":", 1)[1].strip("/"))
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
    except OSError:
        return "the chat page is not running (the server started without it): c opens the chat here"
    if opener(url):
        return f"opened {url} in the browser"
    return f"no browser on this screen: open {url} on this computer"


def run(cfg, key=None, chat=None):
    """The monitor until q; True when the user asked to stop the model."""
    screens.enable_vt()
    m = Monitor(cfg, key)
    note_at = 0.0
    stop = threading.Event()
    threading.Thread(target=m.watch, args=(stop,), daemon=True).start()
    sys.stdout.write("\x1b[?25l\x1b[2J")
    try:
        while True:
            m.draw()
            k = screens.read_key(timeout=1.0)
            if note_at and time.time() - note_at > 8:   # what w did, shown for a few seconds
                m.note, note_at = "", 0.0
            if k is None:
                continue
            if k in ("q", "esc", "ctrl-c"):
                return False
            if k in ("right", "tab"):
                m.view = (m.view + 1) % len(VIEWS)
            elif k == "left":
                m.view = (m.view - 1) % len(VIEWS)
            elif k and k.isdigit() and 1 <= int(k) <= len(VIEWS):
                m.view = int(k) - 1
            elif k == "w":
                m.note, note_at = open_page(m.page), time.time()
            elif k == "c" and chat:
                sys.stdout.write("\x1b[?25h\x1b[2J")
                chat()
                sys.stdout.write("\x1b[?25l\x1b[2J")
            elif k == "s":
                m.note = "stop the model? y / n"
                m.draw()
                if screens.read_key() in ("y", "s"):
                    return True
                m.note = ""
    except KeyboardInterrupt:   # Ctrl+C on Windows arrives as an interrupt: the same as q
        return False
    finally:
        stop.set()
        sys.stdout.write("\x1b[?25h\x1b[2J\x1b[H")
        sys.stdout.flush()
