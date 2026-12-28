"""ui/server.py: a request a reverse proxy on this machine relays is not a local user's (#3382).

nginx's stock `proxy_pass http://127.0.0.1:8790` shows the UI a loopback peer and, with its default
`Host $proxy_host`, a loopback Host for every user on the internet. A request that carries a proxy's
forwarding headers therefore gets no session cookie, cannot use one to have COLI_API_KEY attached,
and is refused the page-only routes, unless --proxied-as-local (COLI_UI_PROXIED_AS_LOCAL=1) says the
proxy serves only this machine's users. Without those headers a loopback caller is answered as before.
"""
import contextlib
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C.parent / "ui"))
import server as ui   # noqa: E402

KEY = "colibri-test-key-3382"
XFF = {"X-Forwarded-For": "203.0.113.9"}


class Gateway(BaseHTTPRequestHandler):
    """an API-key-protected gateway that records the Authorization it was sent"""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *_args):
        pass

    def answer(self):
        self.seen.append(self.headers.get("Authorization"))
        ok = self.headers.get("Authorization") == "Bearer " + KEY
        body = json.dumps({"object": "list", "data": []} if ok else {"error": {"message": "no key"}}).encode()
        self.send_response(200 if ok else 401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = answer

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.answer()


class ProxyHeadersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
                     ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote, ui.Handler.api_key,
                     ui.Handler.session_token, ui.Handler.proxied_local, ui.Handler.proxy_logged)
        cls.gw = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        threading.Thread(target=cls.gw.serve_forever, daemon=True).start()
        ui.Handler.backend = urllib.parse.urlparse("http://127.0.0.1:%d" % cls.gw.server_port)
        ui.Handler.models_backend = None
        ui.Handler.models = None   # /models/... answers 404 once past the page-only guard
        ui.Handler.bind_host = "127.0.0.1"
        ui.Handler.allowed_hosts = ()
        ui.Handler.api_key = KEY
        ui.Handler.session_token = "tok-3382"
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
        cls.port = ui.Handler.port = cls.srv.server_port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        for s in (cls.srv, cls.gw):
            s.shutdown()
            s.server_close()
        (ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
         ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote, ui.Handler.api_key,
         ui.Handler.session_token, ui.Handler.proxied_local, ui.Handler.proxy_logged) = cls.saved

    def setUp(self):
        Gateway.seen.clear()
        ui.Handler.allow_remote = False
        ui.Handler.proxied_local = False
        ui.Handler.proxy_logged = False

    def call(self, method, path, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = {"Host": "127.0.0.1:%d" % self.port}   # nginx's default: the upstream's own Host
            hdrs.update(headers or {})
            if method == "POST":
                hdrs.update({"Content-Type": "application/json", "X-Colibri-UI": "1"})
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            resp.read()
            return resp.status, resp.getheader("Set-Cookie")
        finally:
            conn.close()

    def cookie(self):
        return {"Cookie": "%s=%s" % (ui.SESSION_COOKIE, ui.Handler.session_token)}

    def assert_local(self, extra):
        status, set_cookie = self.call("GET", "/", extra)
        self.assertEqual(status, 200)
        self.assertIn(ui.SESSION_COOKIE + "=", set_cookie or "")
        self.assertEqual(self.call("GET", "/v1/models", {**extra, **self.cookie()})[0], 200)
        self.assertEqual(self.call("POST", "/v1/responses", {**extra, **self.cookie()}, b'{"input":"hi"}')[0], 200)
        self.assertEqual(Gateway.seen, ["Bearer " + KEY] * 2)
        self.assertEqual(self.call("GET", "/models/jobs", extra)[0], 404)   # past the page-only guard
        self.assertEqual(self.call("POST", "/models/use", extra)[0], 404)   # no body: these answers leave it unread

    def test_loopback_without_proxy_headers_is_local_as_before(self):
        self.assert_local({})

    def test_a_proxied_request_gets_no_cookie_no_key_and_no_page_only_routes(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            status, set_cookie = self.call("GET", "/", XFF)
            self.assertEqual((status, set_cookie), (200, None))
            self.assertEqual(self.call("GET", "/v1/models", {**XFF, **self.cookie()})[0], 401)
            self.assertEqual(self.call("POST", "/v1/responses", {**XFF, **self.cookie()}, b'{"input":"hi"}')[0], 401)
            self.assertEqual(Gateway.seen, [None, None])   # the key was never attached
            self.assertEqual(self.call("GET", "/models/jobs", XFF)[0], 403)
            self.assertEqual(self.call("POST", "/models/use", XFF)[0], 403)
        self.assertEqual(err.getvalue().count("--proxied-as-local"), 1, err.getvalue())   # said once

    def test_each_proxy_header_counts(self):
        for name in ui.PROXY_HEADERS:
            with self.subTest(header=name):
                status, set_cookie = self.call("GET", "/", {name: "for=203.0.113.9"})
                self.assertEqual((status, set_cookie), (200, None))
                self.assertEqual(self.call("GET", "/models/jobs", {name.lower(): "x"})[0], 403)

    def test_an_explicit_key_still_works_through_the_proxy(self):
        self.assertEqual(self.call("GET", "/v1/models", {**XFF, "Authorization": "Bearer " + KEY})[0], 200)

    def test_the_opt_in_restores_the_local_behaviour(self):
        ui.Handler.proxied_local = True
        self.assert_local(XFF)

    def test_allow_remote_opens_the_page_only_routes_but_not_the_cookie(self):
        ui.Handler.allow_remote = True
        self.assertEqual(self.call("GET", "/models/jobs", XFF)[0], 404)
        self.assertEqual(self.call("GET", "/", XFF)[1], None)


class StartupTest(unittest.TestCase):
    """the real server process: the flag and its environment variable parse"""

    def start(self, *args, env=None):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        environ = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", COLI_API_KEY=KEY)
        environ.pop("COLI_UI_PROXIED_AS_LOCAL", None)
        environ.update(env or {})
        # a backend that is not loopback: no Models page to start in a test
        proc = subprocess.Popen([sys.executable, str(C.parent / "ui" / "server.py"), "--port", str(port),
                                 "--backend", "http://gateway.invalid:8000", *args],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environ)
        self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdout.close(), proc.stderr.close()))
        self.assertIn("colibri UI:", proc.stdout.readline(), proc.poll())
        time.sleep(0.2)
        self.assertIsNone(proc.poll(), "the server exited")
        return port

    def proxied_cookie(self, port):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/", headers=XFF)
            resp = conn.getresponse()
            resp.read()
            return resp.getheader("Set-Cookie")
        finally:
            conn.close()

    def test_off_by_default(self):
        self.assertIsNone(self.proxied_cookie(self.start()))

    def test_the_flag(self):
        self.assertIn(ui.SESSION_COOKIE, self.proxied_cookie(self.start("--proxied-as-local")) or "")

    def test_the_environment_variable(self):
        self.assertIn(ui.SESSION_COOKIE, self.proxied_cookie(self.start(env={"COLI_UI_PROXIED_AS_LOCAL": "1"})) or "")


if __name__ == "__main__":
    unittest.main()
