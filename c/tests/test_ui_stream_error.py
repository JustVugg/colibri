"""ui/index.html: a chat stream that opened in the queue and ends with an error chunk (#3570).

A streamed request that waits in the gateway's queue gets its 200 and stream headers early
(_QueueHeartbeat), then a `: waiting in the queue` comment until admission; a queue timeout or
a prompt past the context after that arrives as a `data:` chunk with the error object and no
choices. The page says the request is queued, then shows that error.

The source check always runs. The browser test needs Playwright and Chromium; run from c/:
  COLI_TEST_BROWSER=1 python3 -m unittest discover -s tests -p test_ui_stream_error.py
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

MESSAGE = "Timed out waiting for the inference engine."
PAGE = Path(__file__).resolve().parents[2] / "ui" / "index.html"


class SourceTest(unittest.TestCase):
    """The page has no JS test harness: the stream loop in generate() is read from index.html"""

    def loop(self):
        page = PAGE.read_text(encoding="utf-8")
        start = page.index("const rd=r.body.getReader()", page.index("async function generate("))
        return page[start:page.index("a.finish=finish||'incomplete'", start)]

    def test_an_error_chunk_throws_before_the_choices_are_read(self):
        loop = self.loop()
        self.assertIn("if(ev.error)throw new Error(", loop)
        self.assertLess(loop.index("ev=JSON.parse(d)"), loop.index("if(ev.error)throw new Error("))
        self.assertLess(loop.index("if(ev.error)throw new Error("), loop.index("const ch=ev.choices"))

    def test_the_queue_comment_sets_the_queued_hint(self):
        loop = self.loop()
        self.assertIn("if(f.startsWith(': waiting in the queue')){phase='queued'", loop)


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
        # what openai_server.py writes for a queue timeout after the early headers
        error = {"error": {"message": MESSAGE, "type": "rate_limit_error", "param": None, "code": "queue_timeout"}}
        self.wfile.write(b": waiting in the queue\n\n")
        self.wfile.flush()
        time.sleep(1.5)
        self.wfile.write(b"data: " + json.dumps(error).encode() + b"\n\n")
        self.wfile.flush()


@unittest.skipUnless(os.environ.get("COLI_TEST_BROWSER") == "1", "optional browser test")
class StreamErrorTest(unittest.TestCase):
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
        server.block_on_close = False   # the page's own /agents lookup runs login shells; don't wait for it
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
        self.url = f"http://127.0.0.1:{server.server_port}/?lang=en"

    def test_the_error_chunk_is_shown(self):
        p = self.page
        p.goto(self.url)
        p.locator("#prompt").wait_for()
        p.locator("#pickerText").filter(has_text="Fake").wait_for()
        p.locator("#prompt").fill("Hello")
        p.locator("#send").click()
        p.locator(".status-line").filter(has_text="Queued").wait_for(timeout=5000)
        p.locator("#send:not(.stop)").wait_for()
        p.locator(".notice").filter(has_text=MESSAGE).wait_for(timeout=10000)
        self.assertEqual(p.get_by_text("Il flusso si è chiuso prima della fine.").count(), 0)
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()
