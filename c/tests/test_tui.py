"""colibri-tui (tui.c), the terminal interface: it builds without a warning, its demo draws and
quits cleanly, and against a server it streams the answer, sends the conversation and the API key,
and shows /health's numbers (the GPU's among them) in its monitor."""
import json
import os
import select
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

C_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CC = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
WINDOWS = os.name == "nt"


def build(out_dir):
    exe = os.path.join(out_dir, "colibri-tui" + (".exe" if WINDOWS else ""))
    cmd = [CC, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", '-DCOLI_VERSION="test"',
           os.path.join(C_DIR, "tui.c"), "-o", exe, "-lm"] + (["-lws2_32"] if WINDOWS else [])
    return exe, subprocess.run(cmd, capture_output=True, text=True, timeout=300)


@unittest.skipUnless(CC, "no C compiler")
class TuiBuildTest(unittest.TestCase):
    def test_builds_without_a_warning(self):
        with tempfile.TemporaryDirectory() as d:
            exe, r = build(d)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(os.path.exists(exe))


class Grid:
    """The cells the TUI's output leaves on a terminal of rows x cols: it writes only the cells that changed, so a
    word on the screen can arrive cut by cursor moves (the cells it kept from the frame before). Cursor positions,
    the text between them, a full clear; the rest of its escapes skipped."""

    def __init__(self, rows, cols):
        self.rows, self.cols, self.y, self.x, self.pending = rows, cols, 0, 0, b""
        self.cells = [[" "] * cols for _ in range(rows)]

    def feed(self, data):
        import unicodedata
        data = self.pending + data
        i, n = 0, len(data)
        while i < n:
            c = data[i]
            if c == 0x1b:
                if i + 1 >= n:
                    break
                k = data[i + 1]
                if k == ord("["):
                    j = i + 2
                    while j < n and not 0x40 <= data[j] <= 0x7e:
                        j += 1
                    if j >= n:
                        break
                    params, fin = data[i + 2:j].decode("latin-1"), chr(data[j])
                    if fin == "H":
                        p = (params.split(";") + ["", ""])[:2]
                        self.y, self.x = int(p[0] or 1) - 1, int(p[1] or 1) - 1
                    elif fin == "J" and params == "2":
                        self.cells = [[" "] * self.cols for _ in range(self.rows)]
                    i = j + 1
                    continue
                if k in (ord("]"), ord("P")):   # a title (to BEL or ST), a sixel picture (to ST)
                    ends = [e for e in (data.find(b"\x07", i) if k == ord("]") else -1, data.find(b"\x1b\\", i)) if e >= 0]
                    if not ends:
                        break
                    e = min(ends)
                    i = e + (1 if data[e] == 7 else 2)
                    continue
                i += 2
                continue
            if c < 0x20:
                i += 1
                continue
            ln = 1 if c < 0x80 else 2 if c < 0xe0 else 3 if c < 0xf0 else 4
            if i + ln > n:
                break
            ch = data[i:i + ln].decode("utf-8", "replace")
            w = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
            if 0 <= self.y < self.rows and 0 <= self.x < self.cols:
                self.cells[self.y][self.x] = ch
                if w == 2 and self.x + 1 < self.cols:
                    self.cells[self.y][self.x + 1] = ""
            self.x += w
            i += ln
        self.pending = data[i:]

    def shows(self, text):
        return any(text in "".join(row) for row in self.cells)


class Screen:
    """The TUI in a pseudo-terminal: what it wrote, the keys we type."""

    def __init__(self, exe, args, env=None, rows=40, cols=140):
        import pty
        import fcntl
        import struct
        import termios
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.execve(exe, [exe] + args, {**os.environ, "LANG": "C.UTF-8", **(env or {})})
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, cols * 10, rows * 20))
        self.out = b""
        self.grid = Grid(rows, cols)

    def pump(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            r, _, _ = select.select([self.fd], [], [], 0.05)
            if r:
                try:
                    chunk = os.read(self.fd, 65536)
                except OSError:
                    return
                if not chunk:
                    return
                self.out += chunk
                self.grid.feed(chunk)

    def wait_for(self, text, seconds=10):
        end = time.time() + seconds
        while time.time() < end and text.encode() not in self.out:
            self.pump(0.1)
        return text.encode() in self.out

    def wait_shows(self, text, seconds=10):
        """text on one row of the screen as it stands now"""
        end = time.time() + seconds
        while time.time() < end and not self.grid.shows(text):
            self.pump(0.1)
        return self.grid.shows(text)

    def screen(self):
        return "\n".join("".join(row).rstrip() for row in self.grid.cells)

    def type(self, data, seconds=30):
        """Written in pieces, reading what the TUI writes meanwhile: a pseudo-terminal's input queue is small
        (about 1 KB on macOS), and a TUI blocked on a full output queue stops reading its input, so one blocking
        write of a long paste waited on the TUI while the TUI waited on us."""
        import fcntl
        data = data.encode() if isinstance(data, str) else data
        flags = fcntl.fcntl(self.fd, fcntl.F_GETFL)
        fcntl.fcntl(self.fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        end = time.time() + seconds
        try:
            while data:
                try:
                    data = data[os.write(self.fd, data[:1024]):]
                except BlockingIOError:
                    if time.time() > end:
                        raise AssertionError("the TUI stopped reading its input: %d bytes left" % len(data))
                    self.pump(0.02)
        finally:
            fcntl.fcntl(self.fd, fcntl.F_SETFL, flags)

    def close(self, seconds=5):
        end = time.time() + seconds
        while time.time() < end:
            self.pump(0.1)
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                os.close(self.fd)
                return os.waitstatus_to_exitcode(status)
        os.kill(self.pid, 9)
        os.waitpid(self.pid, 0)
        os.close(self.fd)
        return None


class FakeServer(BaseHTTPRequestHandler):
    """A coli serve as far as the TUI looks: /health, /v1/models, /profile, /experts, and a chat
    completion streamed in SSE. Every request lands in `seen`."""
    seen = []
    health = {}      # what a test adds to /health

    def log_message(self, *args):
        pass

    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.seen.append(("GET", self.path, self.headers.get("Authorization"), None))
        if self.path == "/health":
            self.reply({"status": "ok", "arch": "tiny", "kv_slots": 1, "context_tokens": 4096, "live": [],
                        "scheduler": {"active": 0, "queued": 0, "capacity": 1, "max_queue": 8,
                                      "completed": 3, "failed": 0, "cancelled": 0},
                        "system": {"ram_total_gb": 8.0, "ram_avail_gb": 4.0, "load1": 0.5, "cores": 4,
                                   "engine_rss_gb": 1.5, "engine_cpu_pct": 50.0,
                                   "gpus": [{"name": "Test GPU", "util": 42.0, "mem_used_gb": 3.0,
                                             "mem_total_gb": 8.0, "temp": 50.0, "power_w": 30.0,
                                             "power_max_w": 70.0}]},
                        **self.health})
        elif self.path == "/v1/models":
            self.reply({"object": "list", "data": [{"id": "tiny-model"}]})
        elif self.path == "/profile":
            self.reply({"seq": 1, "turns": [{"prompt_tokens": 10, "completion_tokens": 5, "forwards": 5,
                                             "wall_s": 1.0, "expert_wait_s": 0.1, "expert_matmul_s": 0.4,
                                             "attention_s": 0.2, "lm_head_s": 0.05, "expert_disk_s": 0.2}]})
        elif self.path.startswith("/experts"):
            self.reply({"rows": 2, "cols": 4, "map": "00" * 8, "hits": "ff", "live_seq": 0})
        else:
            self.send_error(404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode()
        self.seen.append(("POST", self.path, self.headers.get("Authorization"), body))
        self.stream_reply()

    def stream_reply(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        deltas = [{"role": "assistant", "content": ""}, {"reasoning_content": "thinking it over"},
                  {"content": "\n\nHello"}, {"content": " from"}, {"content": " the fake server"}]
        for d in deltas:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": d}]}).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(0.05)
        self.wfile.write(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        self.close_connection = True


class StillThinkingServer(FakeServer):
    """Streams some reasoning and then neither an answer nor an end for a while."""

    def stream_reply(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        delta = {"reasoning_content": "weighing the question"}
        self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode() + b"\n\n")
        self.wfile.flush()
        time.sleep(8)
        self.close_connection = True


class OnlyReasonedServer(FakeServer):
    """Ends at max_tokens before any answer."""

    def stream_reply(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for delta, end in (({"reasoning_content": "weighing "}, None), ({"reasoning_content": "the question"}, None), ({}, "length")):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": end}]}).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(0.2)
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True


@unittest.skipUnless(CC and not WINDOWS, "needs a C compiler and a POSIX pseudo-terminal")
class TuiScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.exe, r = build(cls.dir.name)
        if r.returncode:
            raise AssertionError(r.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def test_the_demo_draws_and_quits_cleanly(self):
        s = Screen(self.exe, ["--demo", "--lang", "en", "--no-sixel"])
        self.assertTrue(s.wait_for("Ask anything"), s.out[-400:])
        self.assertIn(b"colibri", s.out)
        s.type("\x11")                                  # ctrl+q
        self.assertEqual(s.close(), 0)
        self.assertIn(b"\x1b[?1049l", s.out)            # the terminal's own screen is back

    def test_against_a_server_it_streams_sends_the_key_and_shows_health(self):
        FakeServer.seen = []
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)   # listening already: the TUI may connect
        url = "http://127.0.0.1:%d" % httpd.server_address[1]
        # the fork before the server's thread: forking a threaded process is what Python warns about
        s = Screen(self.exe, ["--server", url, "--lang", "en", "--no-sixel"], {"COLI_API_KEY": "s3cret"})
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            self.assertTrue(s.wait_for("tiny-model"), s.out[-400:])
            s.type("hi there")
            s.type("\r")
            for word in ("Hello", "from", "fake server"):
                self.assertTrue(s.wait_for(word), word)
            posts = [x for x in FakeServer.seen if x[0] == "POST"]
            self.assertEqual(len(posts), 1)
            self.assertEqual(posts[0][1], "/v1/chat/completions")
            self.assertEqual(posts[0][2], "Bearer s3cret")
            req = json.loads(posts[0][3])
            self.assertTrue(req["stream"])
            self.assertEqual(req["model"], "tiny-model")
            self.assertEqual(req["messages"], [{"role": "user", "content": "hi there"}])
            s.type("\x1bOQ")                            # F2: the monitor
            self.assertTrue(s.wait_for("42%"), s.out[-600:])          # the GPU's use, from /health
            self.assertTrue(s.wait_for("Test GPU"), s.out[-600:])
            self.assertTrue(any(x[1] == "/profile" for x in FakeServer.seen))
            self.assertTrue(all(x[2] == "Bearer s3cret" for x in FakeServer.seen))
            s.type("\x1b")
            s.pump(0.3)
            s.type("\x11")
            self.assertEqual(s.close(), 0)
        finally:
            httpd.shutdown()
            httpd.server_close()


    def test_dropped_files_go_with_the_message(self):
        # a terminal drops files as their paths, pasted: a text file read directly, a Word file through
        # the chat page's reader (COLI_DOCS), a picture as an image_url; one more path typed by hand
        import base64
        import sys
        import zipfile
        FakeServer.seen = []
        with tempfile.TemporaryDirectory() as d:
            note = os.path.join(d, "note.txt")
            with open(note, "w") as f:
                f.write("hello from the file")
            pic = os.path.join(d, "my pic.png")
            png = b"\x89PNG\r\n\x1a\n" + bytes(range(64))
            with open(pic, "wb") as f:
                f.write(png)
            word = os.path.join(d, "report.docx")
            with zipfile.ZipFile(word, "w") as z:
                z.writestr("word/document.xml",
                           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                           "<w:body><w:p><w:r><w:t>Words of the report</w:t></w:r></w:p></w:body></w:document>")
            later = os.path.join(d, "later.md")
            with open(later, "w") as f:
                f.write("# typed later")
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
            url = "http://127.0.0.1:%d" % httpd.server_address[1]
            docs = os.path.join(os.path.dirname(C_DIR), "ui", "docs.py")
            s = Screen(self.exe, ["--server", url, "--lang", "en", "--no-sixel"],
                       {"COLI_DOCS": docs, "COLI_PYTHON": sys.executable})
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                self.assertTrue(s.wait_for("tiny-model"), s.out[-400:])
                s.type("\x1b[200~%s '%s' %s\x1b[201~" % (note, pic, word.replace(" ", "\\ ")))
                self.assertTrue(s.wait_for("Attached: note.txt"), s.out[-600:])
                s.type("what are these? " + later)
                s.type("\r")
                self.assertTrue(s.wait_for("fake server"), s.out[-600:])
                posts = [x for x in FakeServer.seen if x[0] == "POST"]
                self.assertEqual(len(posts), 1)
                content = json.loads(posts[0][3])["messages"][0]["content"]
                self.assertEqual(content[0]["type"], "text")
                text = content[0]["text"]
                for part in ('Attached document "note.txt"', "hello from the file", 'Attached document "report.docx"',
                             "Words of the report", 'Attached document "later.md"', "# typed later"):
                    self.assertIn(part, text)
                self.assertTrue(text.endswith("---\n\nwhat are these?"), text[-80:])
                self.assertNotIn(d, text)                       # the paths left the message
                self.assertEqual(len(content), 2)
                self.assertEqual(content[1]["type"], "image_url")
                head, data = content[1]["image_url"]["url"].split(",", 1)
                self.assertEqual(head, "data:image/png;base64")
                self.assertEqual(base64.b64decode(data), png)
                s.type("\x11")
                self.assertEqual(s.close(), 0)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_a_drag_copies_the_text(self):
        # the terminal's selection does not reach a program that reads the mouse: a drag selects here,
        # the release copies (OSC 52 on a terminal without a desktop's clipboard tool)
        import base64
        s = Screen(self.exe, ["--demo", "--lang", "en", "--no-sixel"], {"DISPLAY": "", "WAYLAND_DISPLAY": ""})
        self.assertTrue(s.wait_for("Ask anything"), s.out[-400:])
        s.type("\x1b[<0;1;1M\x1b[<32;60;3M\x1b[<32;140;40M\x1b[<0;140;40m")
        self.assertTrue(s.wait_for("characters copied"), s.out[-600:])
        start = s.out.index(b"\x1b]52;c;") + 7
        copied = base64.b64decode(s.out[start:s.out.index(b"\x07", start)]).decode()
        self.assertIn("colibri", copied)
        self.assertIn("Ask anything", copied)
        self.assertFalse(any(line != line.rstrip() for line in copied.split("\n")))   # no trailing blanks
        s.type("\x11")
        self.assertEqual(s.close(), 0)


LONG_CODE = ("def greet(name):\n    message = 'hello ' + name + ', this line is long on purpose so that the screen wraps it "
             "at the edge of the window, and the copy has to give it back whole'\n    return message")
LONG_ANSWER = ("Here is the code:\n\n```python\n" + LONG_CODE + "\n```\n\n" +
               "\n".join("Line %d of the explanation, past the bottom of the screen." % i for i in range(1, 61)) +
               "\n\n```sh\necho done\n```\nThe end.")


def tiny_png(w=8, h=6):
    import struct
    import zlib
    raw = b"".join(b"\x00" + bytes(v for x in range(w) for v in (x * 30, y * 40, 200)) for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


class LongAnswerServer(FakeServer):
    """A chat model whose answer is longer than the screen and holds two code blocks."""
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode()
        self.seen.append(("POST", self.path, self.headers.get("Authorization"), body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i in range(0, len(LONG_ANSWER), 50):
            d = {"content": LONG_ANSWER[i:i + 50]}
            self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": d}]}).encode() + b"\n\n")
        self.wfile.write(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
        self.close_connection = True


class ImageServer(FakeServer):
    """An image model (Qwen-Image): /v1/models says image_generation, chat is refused as coli serve refuses it."""
    def do_GET(self):
        if self.path == "/v1/models":
            self.seen.append(("GET", self.path, None, None))
            self.reply({"object": "list", "data": [{"id": "qwen-image", "capabilities": ["image_generation"]}]})
        else:
            super().do_GET()

    def do_POST(self):
        import base64
        body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode()
        self.seen.append(("POST", self.path, self.headers.get("Authorization"), body))
        if self.path != "/v1/images/generations":
            data = json.dumps({"error": {"message": "`qwen-image` is an image generation model and does not chat"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.reply({"created": 1, "data": [{"b64_json": base64.b64encode(tiny_png()).decode(), "revised_prompt": None}],
                    "colibri": {"width": 8, "height": 6, "seed": 77, "steps": 4, "timings": {}}})


def osc52(s, seconds=5):
    """the text of the next OSC 52 the TUI writes (the terminal's clipboard), from s.out as it is now. The
    screen itself is not read for this: each frame writes only the cells that changed, so a word on it
    can arrive cut by cursor moves."""
    import base64
    end = time.time() + seconds
    while time.time() < end and not (b"\x1b]52;c;" in s.out and b"\x07" in s.out[s.out.find(b"\x1b]52;c;"):]):
        s.pump(0.1)
    start = s.out.index(b"\x1b]52;c;") + 7
    return base64.b64decode(s.out[start:s.out.index(b"\x07", start)]).decode()


def wait_until(cond, s, seconds=10):
    end = time.time() + seconds
    while time.time() < end and not cond():
        s.pump(0.1)
    return cond()


@unittest.skipUnless(CC and not WINDOWS, "needs a C compiler and a POSIX pseudo-terminal")
class TuiCopyAndPictureTest(unittest.TestCase):
    """A drag copies the cells on the screen: an answer longer than the screen comes out cut, a code line
    the screen wrapped comes out as two. ctrl+y and ctrl+k (and each answer's and code block's copy
    button) copy what the model wrote. An image model's turn goes to /v1/images/generations and the
    picture is drawn in half blocks and saved."""
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.exe, r = build(cls.dir.name)
        if r.returncode:
            raise AssertionError(r.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def serve(self, handler, env=None):
        handler.seen = []
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        url = "http://127.0.0.1:%d" % httpd.server_address[1]
        s = Screen(self.exe, ["--server", url, "--lang", "en", "--no-sixel"],
                   {"DISPLAY": "", "WAYLAND_DISPLAY": "", **(env or {})})
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return s, httpd

    def test_the_whole_answer_and_its_last_code_block(self):
        s, httpd = self.serve(LongAnswerServer)
        try:
            self.assertTrue(s.wait_for("tiny-model"), s.out[-400:])
            s.type("write a function\r")
            self.assertTrue(wait_until(lambda: any(x[0] == "POST" for x in LongAnswerServer.seen), s))
            s.pump(2.0)                                     # the stream's end
            s.out = b""
            s.type("\x19")                                  # ctrl+y: the last answer
            self.assertEqual(osc52(s), LONG_ANSWER)
            s.out = b""
            s.type("\x0b")                                  # ctrl+k: its last code block
            self.assertEqual(osc52(s), "echo done")
            s.type("\x11")
            self.assertEqual(s.close(), 0)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_an_image_model_draws_and_saves_the_picture(self):
        with tempfile.TemporaryDirectory() as home:
            s, httpd = self.serve(ImageServer, {"HOME": home})
            try:
                self.assertTrue(s.wait_for("qwen-image"), s.out[-400:])
                s.type("a red hummingbird\r")
                pics = os.path.join(home, "colibri-images")
                self.assertTrue(wait_until(lambda: os.path.isdir(pics) and os.listdir(pics), s), s.out[-600:])
                s.pump(1.0)
                posts = [x for x in ImageServer.seen if x[0] == "POST"]
                self.assertEqual([p[1] for p in posts], ["/v1/images/generations"])
                req = json.loads(posts[0][3])
                self.assertEqual((req["model"], req["prompt"], req["response_format"], req["n"]),
                                 ("qwen-image", "a red hummingbird", "b64_json", 1))
                self.assertIn("▀".encode(), s.out)     # the picture, in half blocks
                saved = os.listdir(os.path.join(home, "colibri-images"))
                self.assertEqual(len(saved), 1)
                path = os.path.join(home, "colibri-images", saved[0])
                with open(path, "rb") as f:
                    self.assertEqual(f.read(), tiny_png())
                s.out = b""
                s.type("\x19")                              # ctrl+y on a picture: its file
                self.assertEqual(osc52(s), path)
                s.type("\x11")
                self.assertEqual(s.close(), 0)
            finally:
                httpd.shutdown()
                httpd.server_close()


class FlakyServer(FakeServer):
    """The first chat request fails (a 500 with the engine's message), the next ones stream."""
    fails = 1

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode()
        self.seen.append(("POST", self.path, self.headers.get("Authorization"), body))
        if FlakyServer.fails > 0:
            FlakyServer.fails -= 1
            data = json.dumps({"error": {"message": "engine busy"}}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.stream_reply()


class OtherModelServer(FakeServer):
    """The same server restarted with another model."""
    def do_GET(self):
        if self.path == "/v1/models":
            self.seen.append(("GET", self.path, None, None))
            self.reply({"object": "list", "data": [{"id": "other-model"}]})
        else:
            super().do_GET()


def sgr(x, y, button=0, press=True):
    """an SGR mouse report for the cell (x, y), counted from 0"""
    return "\x1b[<%d;%d;%d%s" % (button, x + 1, y + 1, "M" if press else "m")


def click(x, y):
    return sgr(x, y) + sgr(x, y, press=False)


def messages(seen):
    return [json.loads(x[3])["messages"] for x in seen if x[0] == "POST"]


class ThinksServer(FakeServer):
    health = {"thinking_default": True}


class ThinksNotServer(FakeServer):
    health = {"thinking_default": False}


class NoThinkingModeServer(FakeServer):
    health = {"thinking_default": None}


@unittest.skipUnless(CC and not WINDOWS, "needs a C compiler and a POSIX pseudo-terminal")
class TuiInteractionTest(unittest.TestCase):
    """The keys terminals send (F keys, enter with a modifier, alt), the input's words and lines, /commands, the
    conversations' menu and list, the mouse on the palette, the monitor and the input, the server's state and a
    failed turn retried (#3397-#3402). On a 140 x 40 screen the sidebar is 34 columns wide: the chat starts at
    column 37, the input's text at 39 on row 37 (one line), the status line is row 39."""
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.exe, r = build(cls.dir.name)
        if r.returncode:
            raise AssertionError(r.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def demo(self, **kw):
        s = Screen(self.exe, ["--demo", "--lang", "en", "--no-sixel"], {"DISPLAY": "", "WAYLAND_DISPLAY": ""}, **kw)
        self.assertTrue(s.wait_shows("Ask anything"), s.screen())
        s.pump(0.3)
        return s

    def serve(self, handler, **kw):
        handler.seen = []
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        url = "http://127.0.0.1:%d" % httpd.server_address[1]
        s = Screen(self.exe, ["--server", url, "--lang", "en", "--no-sixel"], {"DISPLAY": "", "WAYLAND_DISPLAY": ""}, **kw)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.assertTrue(s.wait_shows("tiny-model"), s.screen())
        s.pump(0.3)
        return s, httpd

    def quit(self, s):
        s.type("\x11")
        self.assertEqual(s.close(), 0)

    def test_function_keys_as_terminals_send_them(self):
        s = self.demo()
        for keys in ("\x1b[12~", "\x1b[[B", "\x1b[1;2Q"):      # F2: xterm and tmux, the Linux console, xterm with shift
            s.out = b""
            s.type(keys)
            self.assertTrue(s.wait_shows("simulated numbers"), (keys, s.screen()))
            s.type("\x1b")
            s.pump(0.3)
        s.out = b""
        s.type("\x1b[11~")                                   # F1: the commands
        self.assertTrue(s.wait_shows("Commands"), s.screen())
        s.type("\x1b")
        self.quit(s)

    def test_enter_with_a_modifier_is_a_line_break(self):
        s, _ = self.serve(FakeServer)
        s.type("line one")
        s.type("\x1b\r")                                     # alt+enter
        s.type("line two")
        s.type("\x1b[13;2u")                                 # shift+enter, CSI u
        s.type("line three")
        s.type("\x1b[27;2;13~")                              # shift+enter, modifyOtherKeys
        s.type("line four")
        s.pump(0.3)
        self.assertEqual(messages(FakeServer.seen), [])      # nothing sent yet
        s.type("\r")
        self.assertTrue(s.wait_shows("fake server"), s.screen())
        self.assertEqual(messages(FakeServer.seen),
                         [[{"role": "user", "content": "line one\nline two\nline three\nline four"}]])
        self.quit(s)

    def test_a_long_paste_is_sent_whole(self):
        # #3484: the input held 4095 bytes and dropped the rest of a paste without a word
        s, _ = self.serve(FakeServer)
        text = "".join("line %05d of a pasted log\n" % i for i in range(500)).rstrip("\n")   # ~13 KB
        s.type("\x1b[200~" + text + "\x1b[201~")
        s.pump(0.5)
        s.type("\r")
        self.assertTrue(wait_until(lambda: messages(FakeServer.seen), s, 20), s.out[-400:])
        self.assertEqual(messages(FakeServer.seen)[0][-1]["content"], text)
        self.quit(s)

    def test_a_paste_past_256_lines_keeps_its_lines(self):
        # #3576: the input's layout kept 256 line starts: every later line was drawn on the 256th, run together,
        # and the cursor and up/down went by the wrong lines
        s, _ = self.serve(FakeServer)
        text = "\n".join("row %05d" % i for i in range(300))
        s.type("\x1b[200~" + text + "\x1b[201~")
        s.pump(0.5)
        screen = s.screen()
        self.assertIn("row 00299", screen)
        self.assertIn("row 00298", screen)
        self.assertNotIn("row 00255row", screen)
        s.type("\x1b[A!")                                    # up: the end of row 00298
        s.type("\r")
        self.assertTrue(wait_until(lambda: messages(FakeServer.seen), s, 20), s.out[-400:])
        self.assertEqual(messages(FakeServer.seen)[0][-1]["content"], text.replace("row 00298", "row 00298!"))
        self.quit(s)

    def test_words_and_lines_in_the_input(self):
        s, _ = self.serve(FakeServer)
        s.type("alpha beta gamma")
        s.type("\x1bb")                                      # alt+b: before gamma
        s.type("NEW ")
        s.type("\x1b[1;5D\x1b[1;5D")                         # ctrl+left twice: before beta
        s.type("\x1b\x7f")                                   # alt+backspace: alpha goes
        s.type("\x1bf")                                      # alt+f: after beta
        s.type("!")
        s.type("\r")
        self.assertTrue(s.wait_shows("fake server"), s.screen())
        s.pump(0.5)
        s.type("first\nsecond")                              # two lines (ctrl+j)
        s.type("\x1b[A!")                                    # up: the end of the first line
        s.type("\x1b[B?")                                    # down: the end of the second
        s.type("\r")
        self.assertTrue(wait_until(lambda: len(messages(FakeServer.seen)) == 2, s), s.out[-400:])
        sent = [m[-1]["content"] for m in messages(FakeServer.seen)]
        self.assertEqual(sent, ["beta! NEW gamma", "first!\nsecond?"])
        self.quit(s)

    def test_a_click_puts_the_cursor_in_the_input(self):
        s, _ = self.serve(FakeServer)
        s.type("abcdef")
        s.pump(0.3)
        s.type(click(41, 37))                                # the cell of c
        s.type("X\r")
        self.assertTrue(wait_until(lambda: messages(FakeServer.seen), s), s.out[-400:])
        self.assertEqual(messages(FakeServer.seen)[0][-1]["content"], "abXcdef")
        self.quit(s)

    def test_slash_commands(self):
        s = self.demo()
        s.type("/mo")
        self.assertTrue(s.wait_shows("/monitor"), s.screen())   # the list above the input
        s.out = b""
        s.type("\x1b[B\r")                                   # down: /monitor, enter runs it
        self.assertTrue(s.wait_shows("simulated numbers"), s.screen())
        s.type("\x1b")
        s.pump(0.3)
        s.type("/exp\t")                                     # tab completes /experts
        s.pump(0.3)
        s.out = b""
        s.type("\r")
        self.assertTrue(s.wait_shows("layers \u00b7"), s.screen())   # the expert map
        self.quit(s)

    def test_the_reasoning_shows_while_the_model_is_still_thinking(self):
        s, _ = self.serve(StillThinkingServer)
        s.type("hi\r")
        self.assertTrue(s.wait_shows("reasoning "), s.screen())
        s.type("\x12")                                       # ctrl+r
        self.assertTrue(s.wait_shows("weighing the question", 4), s.screen())
        self.quit(s)

    def test_a_turn_stopped_while_reasoning_keeps_it(self):
        s, _ = self.serve(StillThinkingServer)
        s.type("hi\r")
        self.assertTrue(s.wait_shows("reasoning "), s.screen())
        s.type("\x1b")
        self.assertTrue(s.wait_shows("ctrl+p commands"), s.screen())   # stopped
        s.type("\x12")
        self.assertTrue(s.wait_shows("weighing the question", 4), s.screen())
        self.quit(s)

    def test_a_reply_that_only_reasoned_shows_it_as_it_says(self):
        s, _ = self.serve(OnlyReasonedServer)
        s.type("hi\r")
        self.assertTrue(s.wait_shows("ctrl+r shows it"), s.screen())
        s.type("\x12")
        self.assertTrue(s.wait_shows("weighing the question", 4), s.screen())
        self.assertTrue(s.wait_shows("\u00b7 reasoning ", 4), s.screen())   # its time, to click
        self.quit(s)

    def test_an_unknown_command_is_not_sent_and_a_path_is(self):
        s, _ = self.serve(FakeServer)
        s.type("/foo\r")
        self.assertTrue(s.wait_shows("Unknown command: /foo"), s.screen())
        self.assertEqual(messages(FakeServer.seen), [])
        s.type("\x15/v1/chat/completions\r")                 # ctrl+u, then a path: a message
        self.assertTrue(wait_until(lambda: messages(FakeServer.seen), s), s.out[-400:])
        self.assertEqual(messages(FakeServer.seen)[0][-1]["content"], "/v1/chat/completions")
        self.quit(s)

    def test_a_failed_turn_is_retried(self):
        FlakyServer.fails = 1
        s, _ = self.serve(FlakyServer)
        s.type("hi\r")
        self.assertTrue(s.wait_shows("engine busy"), s.screen())
        self.assertTrue(s.wait_shows("retry"), s.screen())     # the button on the failed answer
        s.type("/retry")
        s.pump(0.3)
        s.type("\r")
        self.assertTrue(s.wait_shows("fake server"), s.screen())
        self.assertEqual(messages(FlakyServer.seen), [[{"role": "user", "content": "hi"}]] * 2)
        self.quit(s)

    def test_offline_said_in_words_and_the_model_read_again(self):
        s, httpd = self.serve(FakeServer)
        port = httpd.server_address[1]
        httpd.shutdown()
        httpd.server_close()
        self.assertTrue(s.wait_shows("○ offline", 15), s.screen())
        other = ThreadingHTTPServer(("127.0.0.1", port), OtherModelServer)
        threading.Thread(target=other.serve_forever, daemon=True).start()
        try:
            self.assertTrue(s.wait_shows("now serves: other-model", 15), s.screen())
            self.assertTrue(s.wait_shows("● live"), s.screen())
            self.quit(s)
        finally:
            other.shutdown()
            other.server_close()

    def test_a_right_click_closes_a_conversation_and_keeps_the_current_one(self):
        s = self.demo()                                      # three conversations, rows 5, 8 and 11
        s.type(click(4, 11))                                 # the third one
        self.assertTrue(s.wait_for("\x1b]0;colibri: README in Japanese"), s.out[-400:])   # the window's title
        s.type(sgr(4, 5, button=2))                          # a right click on the first
        self.assertTrue(s.wait_shows("Close conversation"), s.screen())
        s.type("\x1b")                                       # esc: nothing closed
        s.pump(0.3)
        self.assertNotIn(b"Conversation closed", s.out)
        s.type(sgr(4, 5, button=2))
        self.assertTrue(s.wait_shows("Close conversation"), s.screen())
        s.pump(0.2)
        s.out = b""
        s.type(click(7, 6))                                  # the menu's row
        self.assertTrue(s.wait_shows("Conversation closed"), s.screen())
        s.pump(0.3)
        self.assertNotIn(b"\x1b]0;", s.out)                   # the window's title did not change: the same conversation
        self.quit(s)

    def thinking_turns(self, handler, steps):
        """Each step: the keys typed, what the TUI says then, and the enable_thinking of the next request
        (None: not in it)."""
        s, _ = self.serve(handler)
        s.pump(2.5)                                          # /health read
        for n, (keys, says, sent) in enumerate(steps, 1):
            s.type(keys)
            if says:
                self.assertTrue(s.wait_shows(says), s.screen())
            s.type("hi\r")
            self.assertTrue(wait_until(lambda: sum(x[0] == "POST" for x in handler.seen) == n, s), s.out[-400:])
            body = json.loads([x[3] for x in handler.seen if x[0] == "POST"][-1])
            self.assertIs(body.get("enable_thinking"), sent)
            self.assertEqual("enable_thinking" in body, sent is not None)
            s.pump(0.8)                                      # the answer ends
        self.quit(s)

    def test_thinking_starts_as_the_server_has_it_and_the_command_and_key_turn_it(self):
        self.thinking_turns(ThinksServer, [
            ("", None, None),
            ("/think\r", "Model thinking off", False),
            ("\x14", "Model thinking on", True)])
        self.thinking_turns(ThinksNotServer, [
            ("", None, None),
            ("\x14", "Model thinking on", True)])

    def test_thinking_on_a_model_without_it_and_on_a_server_that_does_not_say(self):
        self.thinking_turns(NoThinkingModeServer, [
            ("\x14", "This model has no thinking mode", None)])
        self.thinking_turns(FakeServer, [
            ("", None, None),
            ("\x14", "Model thinking on", True)])

    def test_the_palette_and_the_monitor_take_clicks(self):
        s = self.demo()
        s.type("\x10ling")                                   # ctrl+p, one row: the language
        self.assertTrue(s.wait_shows("Lingua"), s.screen())
        s.type(click(50, 11))                                # the palette's first row (x 39, y 8, 62 wide)
        self.assertTrue(s.wait_shows("Chiedi qualcosa"), s.screen())   # Italian now
        s.type("\x1b[12~")                                   # the monitor
        self.assertTrue(s.wait_shows("Panoramica"), s.screen())
        s.type(click(60, 1))                                 # its second tab
        self.assertTrue(s.wait_shows("Dove il motore spende"), s.screen())
        s.out = b""
        s.type(click(132, 39))                               # esc chat
        self.assertTrue(s.wait_shows("Chiedi qualcosa"), s.screen())
        s.out = b""
        s.type(click(136, 39))                               # the status line's ctrl+p
        self.assertTrue(s.wait_shows("Comandi"), s.screen())
        self.quit(s)

    def test_tab_lists_the_conversations_on_a_narrow_terminal(self):
        s = self.demo(cols=80, rows=24)                       # no sidebar below 90 columns
        s.type("\t")
        self.assertTrue(s.wait_shows("Conversations"), s.screen())
        s.type("readme\r")
        self.assertTrue(s.wait_for("\x1b]0;colibri: README in Japanese"), s.out[-400:])   # the window's title
        self.quit(s)

    def test_the_sidebar_scrolls_on_its_own_and_an_empty_chat_does_not(self):
        s, _ = self.serve(LongAnswerServer, rows=16, cols=100)   # three conversations fit
        for k in range(4):
            if k:
                s.type("\x0e")                               # ctrl+n
            s.type("\x1b[5~" * 3)                            # page up on an empty conversation
            s.type("question %d\r" % k)
            self.assertTrue(wait_until(lambda: len(messages(LongAnswerServer.seen)) == k + 1, s), s.out[-400:])
            s.pump(1.5)
        self.assertNotIn(b"newer: page down", s.out)          # every answer pinned to the bottom
        self.assertTrue(s.wait_shows("↓ 1"), s.screen())  # one more below
        s.out = b""
        s.type(sgr(5, 8, button=65))                         # the wheel down over the sidebar
        self.assertTrue(s.wait_shows("↑ 1"), s.screen())
        self.quit(s)

if __name__ == "__main__":
    unittest.main()
