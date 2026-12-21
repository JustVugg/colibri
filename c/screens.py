"""The full-screen steps `colibri launch` walks through: a list to choose from (typing filters it where the screen
searches), a line to type, the launch's stages with their bars. Arrows move, Enter goes on, Esc goes back a step
(or clears the search first), ? or F1 explains the screen, Ctrl+C leaves. The standard library only (a terminal
bundle's Python, and Windows' has no curses): raw keys through termios or msvcrt, the screen drawn with ANSI
sequences (Windows 10 and later take them once VT processing is on).

    menu(title, rows, ...)   -> the chosen row's "value" (its index when it has none), a key, BACK or QUIT
    ask(title, prompt, ...)  -> the text typed, BACK or QUIT
    Stages(...)              the launch's stages, drawn as they report
"""
import os
import re
import shutil
import sys
import time

BACK, QUIT = "back", "quit"
WIN = os.name == "nt"

BOLD, DIM, REV, RESET = "\x1b[1m", "\x1b[2m", "\x1b[7m", "\x1b[0m"
GREEN, YELLOW, RED, CYAN = "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[36m"
TONE = {"ok": GREEN, "tight": YELLOW, "no": RED, "dim": DIM, "accent": CYAN, "": ""}
# the classic Windows console's font (Consolas) has no star or tick; Windows Terminal, and every other terminal, do
PLAIN = WIN and not os.environ.get("WT_SESSION")
STAR, TICK = ("*", "+") if PLAIN else ("\u2605", "\u2713")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM") != "dumb"


def enable_vt():
    if not WIN:
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, mode.value | 0x0004)   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        k.SetConsoleOutputCP(65001)
    except Exception:
        pass


def read_key(timeout=None):
    """One key: up, down, left, right, enter, esc, backspace, delete, home, end, pgup, pgdn, tab, f1, f2, ctrl-c,
    ctrl-u, or the character typed; None when `timeout` seconds pass without one."""
    if WIN:
        import msvcrt
        if timeout is not None:
            end = time.time() + timeout
            while not msvcrt.kbhit():
                if time.time() >= end:
                    return None
                time.sleep(0.03)
        c = msvcrt.getwch()
        if c in ("\x00", "\xe0"):
            return {"H": "up", "P": "down", "K": "left", "M": "right", "G": "home", "O": "end", "I": "pgup",
                    "Q": "pgdn", "S": "delete", ";": "f1", "<": "f2"}.get(msvcrt.getwch(), "")
        return {"\r": "enter", "\x1b": "esc", "\x08": "backspace", "\t": "tab", "\x03": "ctrl-c",
                "\x15": "ctrl-u"}.get(c, c)
    import select
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd, termios.TCSANOW)   # TCSANOW: keys typed ahead stay queued (the default flushes them)
        if timeout is not None and not select.select([fd], [], [], timeout)[0]:
            return None
        c = os.read(fd, 1)
        if c == b"\x1b":
            if not select.select([fd], [], [], 0.05)[0]:
                return "esc"
            seq = os.read(fd, 1)
            if seq not in (b"[", b"O"):
                return "esc"
            body = b""
            while True:
                ch = os.read(fd, 1)
                if not ch or (0x40 <= ch[0] <= 0x7e):
                    body += ch
                    break
                body += ch
            return {b"A": "up", b"B": "down", b"C": "right", b"D": "left", b"H": "home", b"F": "end",
                    b"5~": "pgup", b"6~": "pgdn", b"1~": "home", b"4~": "end", b"3~": "delete", b"P": "f1",
                    b"11~": "f1", b"Q": "f2", b"12~": "f2"}.get(body, "")
        special = {b"\r": "enter", b"\n": "enter", b"\x7f": "backspace", b"\x08": "backspace", b"\t": "tab",
                   b"\x03": "ctrl-c", b"\x15": "ctrl-u"}
        if c in special:
            return special[c]
        while True:   # a character of several bytes
            try:
                return c.decode("utf-8")
            except UnicodeDecodeError:
                if len(c) >= 4:
                    return ""
                c += os.read(fd, 1)
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, old)


def width():
    return max(40, shutil.get_terminal_size((100, 30)).columns)


def height():
    return max(12, shutil.get_terminal_size((100, 30)).lines)


def visible_len(text):
    return len(ANSI.sub("", text))


def clip(text, w):
    return text if len(text) <= w else text[:max(0, w - 1)] + "…"


def draw(lines):
    h = height()
    out = ["\x1b[H"]
    for line in lines[:h - 1]:
        out.append(line + "\x1b[K\r\n")
    out.append("\x1b[J")
    sys.stdout.write("".join(out))
    sys.stdout.flush()


def frame(title, step, subtitle):
    w = width()
    head = f"{BOLD}{CYAN}colibri launch{RESET}" + (f"{DIM}   {step}{RESET}" if step else "")
    lines = [head, "", f"{BOLD}{title}{RESET}"]
    for part in (subtitle or "").split("\n"):
        if part:
            lines.append(DIM + clip(part, w) + RESET)
    lines.append("")
    return lines


def _help(title, step, subtitle, text):
    w = width()
    draw(frame(title, step, subtitle) + [clip(p, w) for p in text.split("\n")] + ["", DIM + "any key: back" + RESET])
    read_key()


def menu(title, rows, *, step="", subtitle="", help_text="", selected=0, keys=None, footer="", search=None,
         empty="nothing matches"):
    """rows: dicts with "label", and optional "right" (a column at the right), "tone" (ok, tight, no, dim, accent),
    "note" (a dimmed line under the selected row), "value" (what choosing it returns), "header" (a dimmed line that
    is not a choice). keys: extra keys the screen takes ({"tab": "your own files"}): the key is returned.
    search: a function text -> rows; typing then filters the list (backspace edits, Esc clears it first)."""
    enable_vt()
    keys = keys or {}
    text = ""
    shown = search(text) if search else rows
    choices = [i for i, r in enumerate(shown) if not r.get("header")]
    sel = choices[min(max(selected, 0), len(choices) - 1)] if choices else 0
    top = 0
    sys.stdout.write("\x1b[?25l\x1b[2J")
    try:
        while True:
            w, h = width(), height()
            lines = frame(title, step, subtitle)
            if search is not None:
                lines.insert(len(lines) - 1, f"  {CYAN}search:{RESET} {BOLD}{text}{RESET}█" if text else
                             f"  {DIM}search: type to filter{RESET}")
            room = max(3, h - len(lines) - 4 - (1 if footer else 0))
            if sel < top:
                top = sel
            if sel >= top + room - 1:
                top = max(0, sel - room + 2)
            if top:
                lines.append(DIM + f"     ↑ {top} more" + RESET)
            if not choices:
                lines.append(DIM + "   " + empty + RESET)
            end = min(len(shown), top + room)
            for i in range(top, end):
                r = shown[i]
                if r.get("header"):
                    lines.append(DIM + "  " + clip(r["label"], w - 2) + RESET)
                    continue
                right = r.get("right", "")
                lw = max(12, w - len(right) - 7)
                label = clip(r["label"], lw).ljust(lw)
                tone = TONE.get(r.get("tone", ""), "")
                if i == sel:
                    lines.append(f"{REV} › {label} {right} {RESET}")
                    if r.get("note"):
                        lines.append(DIM + "     " + clip(r["note"], w - 6) + RESET)
                else:
                    lines.append(f"   {label} {tone}{right}{RESET}")
            if len(shown) > end:
                lines.append(DIM + f"     ↓ {len(shown) - end} more" + RESET)
            extra = "   ".join(f"{k} {v}" for k, v in keys.items())
            hint = ["↑↓ move", "enter choose", "esc " + ("clear" if text else "back"),
                    "? explain" if help_text and search is None else ("f1 explain" if help_text else ""), extra,
                    "q quit" if search is None else "ctrl+c quit"]
            lines += ["", DIM + "   ".join(x for x in hint if x) + RESET]
            if footer:
                lines.append(DIM + clip(footer, w) + RESET)
            draw(lines)
            k = read_key()
            if k == "up":
                prev = [c for c in choices if c < sel]
                sel = prev[-1] if prev else sel
            elif k == "down":
                nxt = [c for c in choices if c > sel]
                sel = nxt[0] if nxt else sel
            elif k == "pgup" and choices:
                sel = max([c for c in choices if c <= max(choices[0], sel - room)] or [choices[0]])
            elif k == "pgdn" and choices:
                sel = min([c for c in choices if c >= min(choices[-1], sel + room)] or [choices[-1]])
            elif k == "home" and choices and (search is None or not text):
                sel = choices[0]
            elif k == "end" and choices and (search is None or not text):
                sel = choices[-1]
            elif k == "enter" and choices:
                r = shown[sel]
                return r["value"] if "value" in r else sel
            elif k == "esc" and text:
                text = ""
            elif k in ("esc", "left") and not text:
                return BACK
            elif k == "ctrl-c" or (k == "q" and search is None):
                return QUIT
            elif k in ("?", "f1") and help_text and (search is None or k == "f1"):
                _help(title, step, subtitle, help_text)
            elif k in keys:
                return k
            elif search is not None and k in ("backspace", "ctrl-u"):
                text = "" if k == "ctrl-u" else text[:-1]
            elif search is not None and len(k) == 1 and k.isprintable():
                text += k
            else:
                continue
            if search is not None and k not in ("up", "down", "pgup", "pgdn", "home", "end"):
                shown = search(text)
                choices = [i for i, r in enumerate(shown) if not r.get("header")]
                sel, top = (choices[0] if choices else 0), 0
    finally:
        sys.stdout.write("\x1b[?25h")
        sys.stdout.flush()


def ask(title, prompt, *, step="", subtitle="", default="", help_text="", check=None, secret=False):
    """A line to type, `default` filled in; check(text) returns an error to show, or None. Returns the text, BACK
    or QUIT."""
    enable_vt()
    text, error = default, ""
    sys.stdout.write("\x1b[2J")
    while True:
        w = width()
        lines = frame(title, step, subtitle)
        lines.append(f"  {prompt} {BOLD}{'*' * len(text) if secret else text}{RESET}█")
        if error:
            lines.append("  " + RED + clip(error, w - 2) + RESET)
        lines += ["", DIM + "enter go on   esc back   ctrl+u clear   " + ("f1 explain   " if help_text else "")
                  + "ctrl+c quit" + RESET]
        draw(lines)
        k = read_key()
        if k == "enter":
            error = check(text) if check else None
            if not error:
                return text
        elif k == "esc":
            return BACK
        elif k == "ctrl-c":
            return QUIT
        elif k == "backspace":
            text = text[:-1]
        elif k == "ctrl-u":
            text = ""
        elif k == "f1" and help_text:
            _help(title, step, subtitle, help_text)
        elif len(k) == 1 and k.isprintable():
            text += k


def clear():
    if interactive():
        sys.stdout.write("\x1b[H\x1b[2J")
        sys.stdout.flush()


class Stages:
    """The launch's stages, each with a mark, a line and a bar, and the last lines the setup said under them."""

    def __init__(self, title, stages, *, live=True):
        self.title = title
        self.order = [k for k, _ in stages]
        self.words = dict(stages)
        self.state = {k: {"text": "", "pct": None, "status": "wait"} for k in self.order}
        self.log = []
        self.notes = []
        self.live = live and interactive()
        self.last = 0.0
        if self.live:
            enable_vt()
            sys.stdout.write("\x1b[?25l\x1b[2J")

    def stage(self, key, text=None, pct=None, done=False, warn=False):
        if key not in self.state:
            return
        for k in self.order:   # the stages before this one are finished
            if k == key:
                break
            if self.state[k]["status"] in ("wait", "run"):
                self.state[k]["status"] = "done" if self.state[k]["text"] else "skip"
        st = self.state[key]
        if text is not None:
            st["text"] = text
        st["pct"] = pct
        st["status"] = "done" if done else ("warn" if warn else "run")
        self.paint(force=done or pct is None)

    def say(self, line):
        line = ANSI.sub("", line.rstrip())
        if line.strip():
            self.log.append(line)
            del self.log[:-200]
        if not self.live and line.strip():
            print(line, flush=True)
        self.paint()

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)
        if not self.live:
            print(text, flush=True)
        self.paint(force=True)

    def finish(self):
        for k in self.order:
            if self.state[k]["status"] in ("wait", "run"):
                self.state[k]["status"] = "done" if self.state[k]["text"] else "skip"
        self.paint(force=True)
        if self.live:
            sys.stdout.write("\x1b[?25h")
            sys.stdout.flush()

    def lines(self):
        w = width()
        out = [f"{BOLD}{CYAN}colibri launch{RESET}   {DIM}{self.title}{RESET}", ""]
        bar_w = max(10, min(30, w - 60))
        for k in self.order:
            st = self.state[k]
            mark = {"wait": "  ", "run": "› ", "done": TICK + " ", "skip": "- ", "warn": "! "}[st["status"]]
            color = {"wait": DIM, "run": CYAN, "done": GREEN, "skip": DIM, "warn": YELLOW}[st["status"]]
            line = f"  {color}{mark}{self.words[k]:<10}{RESET} "
            if st["pct"] is not None and st["status"] == "run":
                filled = int(bar_w * min(100.0, st["pct"]) / 100)
                line += f"{CYAN}{'█' * filled}{DIM}{'░' * (bar_w - filled)}{RESET} {st['pct']:5.1f}%  "
            out.append(line + clip(st["text"], max(10, w - visible_len(line) - 1)))
        for n in self.notes:
            out += ["", "  " + clip(n, w - 2)]
        room = height() - len(out) - 3
        if room > 2 and self.log:
            out += ["", DIM + "  " + "─" * min(60, w - 4) + RESET]
            out += [DIM + "  " + clip(l, w - 2) + RESET for l in self.log[-(room - 2):]]
        return out

    def paint(self, force=False):
        if not self.live:
            return
        now = time.time()
        if not force and now - self.last < 0.2:
            return
        self.last = now
        draw(self.lines())
