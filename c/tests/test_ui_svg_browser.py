"""Optional browser test for SVG chat code-block previews.

With Playwright and Chromium installed, run from c/:
  COLI_TEST_BROWSER=1 python3 -m unittest discover -s tests -p test_ui_svg_browser.py

A fixed streamed answer is served by a fake gateway: no model, GGUF file or GPU is used.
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

VALID = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 150">
  <rect width="300" height="150" rx="15" fill="#2563eb"/>
  <circle cx="150" cy="75" r="40" fill="#facc15"/>
</svg>"""

SECOND = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80">
  <defs><linearGradient id="g"><stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#00f"/></linearGradient></defs>
  <path d="M5 70 L40 10 L75 70 Z" fill="url(#g)" transform="rotate(2 40 40)"/>
  <text x="40" y="76" font-size="10" text-anchor="middle">svg</text>
</svg>"""

MALICIOUS = """<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)" viewBox="0 0 40 40">
  <script>alert(1)</script>
  <foreignObject><div xmlns="http://www.w3.org/1999/xhtml"><script>alert(2)</script></div></foreignObject>
  <a xlink:href="javascript:alert(3)"><rect width="10" height="10"/></a>
  <rect width="40" height="40" fill="url(https://evil.example/x)" onclick="alert(4)"/>
</svg>"""

INVALID = """<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"></svg>"""

ANSWER = "\n".join([
    "First **valid** SVG:",
    "",
    "```svg",
    VALID,
    "```",
    "",
    "Middle text.",
    "",
    "```svg",
    SECOND,
    "```",
    "",
    "Malicious:",
    "",
    "```svg",
    MALICIOUS,
    "```",
    "",
    "Invalid:",
    "",
    "```svg",
    INVALID,
    "```",
    "",
    "```python",
    "print('hello')",
    "```",
    "",
    "```javascript",
    "const x = 1 < 2;",
    "```",
    "",
    "```html",
    "<!doctype html><p>page</p>",
    "```",
    "",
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

        for k in range(0, len(ANSWER), 13):
            chunk({"content": ANSWER[k:k + 13]})
        chunk({}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")


@unittest.skipUnless(os.environ.get("COLI_TEST_BROWSER") == "1", "optional browser test")
class SvgPreviewBrowserTest(unittest.TestCase):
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
        context = browser.new_context(permissions=["clipboard-read", "clipboard-write"])
        self.page = context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("dialog", lambda d: (self.errors.append("dialog " + d.message), d.dismiss()))
        self.url = f"http://127.0.0.1:{server.server_port}/?lang=en"

    def check(self):
        p = self.page
        md = p.locator(".md").last
        self.assertEqual(md.locator(".svgblock").count(), 4)
        self.assertEqual(md.locator(".svgblock img[src^='data:image/svg+xml']").count(), 3)
        self.assertEqual(md.locator(".svgblock .svginvalid").count(), 1)
        self.assertEqual(md.locator("script").count(), 0)
        self.assertEqual(md.locator(".svgblock [onload], .svgblock [onclick]").count(), 0)
        self.assertEqual(md.locator(".codeblock:not(.svgblock)").count(), 3)
        self.assertIn("print('hello')", md.locator(".codeblock:not(.svgblock) code").first.text_content())
        first = md.locator(".svgblock").first
        self.assertEqual(first.locator("code.svgcode").text_content(), VALID)
        self.assertEqual(first.locator("details.svgprev").get_attribute("open"), "")
        self.assertEqual(first.locator("[data-copycode]").count(), 1)
        self.assertEqual(first.locator("[data-svgexpand]").count(), 1)
        self.assertTrue(first.locator("code.svgcode .tok-tag").count() > 0)

    def test_previews_stream_render_and_persist(self):
        p = self.page
        p.goto(self.url)
        p.locator("#prompt").wait_for()
        p.locator("#pickerText").filter(has_text="Fake").wait_for()
        p.locator("#prompt").fill("Draw some SVGs")
        p.locator("#send").click()
        p.locator(".md .svgblock img").first.wait_for(timeout=10000)
        p.locator("#send:not(.stop)").wait_for(timeout=10000)
        p.locator(".msg-actions").last.wait_for()
        self.check()
        p.reload()
        p.locator(".navsession").filter(has_text="Draw some SVGs").dispatch_event("click")
        p.locator(".md .svgblock img").first.wait_for()
        self.check()
        self.assertEqual(self.errors, [])

    def test_copy_expand_collapse_and_themes(self):
        p = self.page
        p.goto(self.url)
        p.locator("#prompt").wait_for()
        p.locator("#pickerText").filter(has_text="Fake").wait_for()
        p.locator("#prompt").fill("SVG controls")
        p.locator("#send").click()
        p.locator("#send:not(.stop)").wait_for(timeout=10000)
        block = p.locator(".md .svgblock").first
        # copy source
        block.locator("[data-copycode]").click()
        self.assertEqual(p.evaluate("navigator.clipboard.readText()"), VALID)
        self.assertEqual(block.locator("[data-copycode]").text_content(), "Copied")
        # expand / shrink
        block.locator("[data-svgexpand]").click()
        self.assertIn("is-expanded", block.get_attribute("class"))
        self.assertEqual(block.locator("[data-svgexpand]").text_content(), "Shrink")
        block.locator("[data-svgexpand]").click()
        self.assertNotIn("is-expanded", block.get_attribute("class"))
        # collapse / open preview
        block.locator("details.svgprev summary").click()
        self.assertFalse(block.locator("details.svgprev").evaluate("e => e.open"))
        block.locator("details.svgprev summary").click()
        self.assertTrue(block.locator("details.svgprev").evaluate("e => e.open"))
        # light and dark themes
        before = block.locator(".svgcanvas").evaluate("e => getComputedStyle(e).backgroundColor")
        p.locator("#themeBtn").click()
        after = block.locator(".svgcanvas").evaluate("e => getComputedStyle(e).backgroundColor")
        self.assertNotEqual(before, after)
        self.assertIn(p.evaluate("document.documentElement.dataset.theme"), ("light", "dark"))
        self.assertTrue(block.locator("img").is_visible())
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()
