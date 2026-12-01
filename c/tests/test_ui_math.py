"""Browser test for the chat's math: LaTeX in an answer drawn as MathML by the page.

With Playwright and Chromium installed, run from c/:
  COLI_TEST_BROWSER=1 python3 -m unittest discover -s tests -p test_ui_math.py
"""
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

REASONING = r"The area is $\pi r^2$, so"
ANSWER = "\n".join([
    r"Inline $x^2 + y^2 = r^2$ and prices of $5 and $10 stay text.",
    "",
    r"$$\int_0^1 x\,dx = \frac{1}{2}$$",
    "",
    r"\[ \begin{pmatrix} a & b \\ c & d \end{pmatrix} \]",
    "",
    r"Code `$HOME` stays, an escaped \$3 is a dollar, and $5 or `$PATH` too.",
    "",
    r"| name | value |",
    r"|---|---|",
    r"| norm | $|x|$ |",
    "",
    r"Tags $\text{<img src=x onerror=alert(1)>}$ are text, and $\frac{1}{$ stays as written.",
    "",
    r"Bars $|x| - 1$, $\binom{n}{k} = {n \choose k}$ and a [link](https://example.com/$y$).",
])


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self.send_json({"status": "ok", "model": "fake-colibri"})
        if self.path.startswith("/v1/models"):
            return self.send_json({"object": "list", "data": [{"id": "fake-colibri", "object": "model"}]})
        self.send_json({})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def chunk(delta, finish=None):
            data = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(0.004)

        # small pieces, so each formula is seen half written while it streams
        for k in range(0, len(REASONING), 5):
            chunk({"reasoning_content": REASONING[k:k + 5]})
        for k in range(0, len(ANSWER), 7):
            chunk({"content": ANSWER[k:k + 7]})
        chunk({}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")


@unittest.skipUnless(os.environ.get("COLI_TEST_BROWSER") == "1", "optional browser test")
class MathRenderTest(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import sync_playwright

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ui"))
        try:
            from server import Handler
        finally:
            sys.path.pop(0)
        backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        threading.Thread(target=backend.serve_forever, daemon=True).start()
        self.addCleanup(backend.server_close)
        self.addCleanup(backend.shutdown)

        class PageHandler(Handler):
            pass
        PageHandler.backend = urlparse(f"http://127.0.0.1:{backend.server_port}")
        server = ThreadingHTTPServer(("127.0.0.1", 0), PageHandler)
        PageHandler.port = server.server_port
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        browser = pw.chromium.launch()
        self.addCleanup(browser.close)
        self.page = browser.new_page()
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("dialog", lambda d: (self.errors.append("dialog " + d.message), d.dismiss()))
        self.url = f"http://127.0.0.1:{server.server_port}/?lang=en"

    def check_answer(self):
        p = self.page
        md = p.locator(".md").last
        self.assertEqual(md.locator("math").count(), 7)
        self.assertEqual(md.locator(".mathblock math[display=block]").count(), 2)
        self.assertEqual(md.locator("math msup").first.text_content(), "x2")
        self.assertEqual(md.locator("mfrac").count(), 3)
        self.assertEqual(md.locator("mtable mtr").count(), 2)
        self.assertEqual(md.locator("table.mdtable math").count(), 1)
        self.assertEqual(md.locator("img").count(), 0)
        self.assertEqual(md.locator("mtext").filter(has_text="<img src=x onerror=alert(1)>").count(), 1)
        text = md.inner_text()
        self.assertIn("prices of $5 and $10 stay text", text)
        self.assertIn("an escaped $3 is a dollar, and $5 or $PATH too.", text)
        self.assertIn(r"$\frac{1}{$ stays as written", text)
        self.assertEqual(md.locator("code").filter(has_text="$HOME").count(), 1)
        self.assertEqual(md.locator("annotation").first.text_content(), "x^2 + y^2 = r^2")
        # the bars of |x| close before the minus, which stays a subtraction
        bars = md.locator("math").nth(5)
        self.assertEqual(bars.locator('mo[lspace="0"]').count(), 2)
        self.assertEqual(bars.locator('mo[form="prefix"]').count(), 0)
        self.assertEqual(md.locator('mfrac[linethickness="0"]').count(), 2)
        # a formula in a link's address is part of the address
        self.assertEqual(md.locator('a[href="https://example.com/$y$"]').filter(has_text="link").count(), 1)

    def test_math_streams_and_reopens(self):
        p = self.page
        p.goto(self.url)
        p.locator("#prompt").wait_for()
        p.locator("#pickerText").filter(has_text="Fake").wait_for()
        p.locator("#prompt").fill("Show some math")
        p.locator("#send").click()
        p.locator(".md math").first.wait_for()
        p.locator("#send:not(.stop)").wait_for()
        p.locator(".msg-actions").last.wait_for()
        self.check_answer()
        think = p.locator(".thinking__body").last
        self.assertEqual(think.locator("math").count(), 1)
        # the saved conversation, opened again after a reload
        p.reload()
        p.locator(".navsession").filter(has_text="Show some math").dispatch_event("click")
        p.locator(".md math").first.wait_for()
        self.check_answer()
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()
