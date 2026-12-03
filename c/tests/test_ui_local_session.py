"""ui/server.py: loopback-only HttpOnly session cookie for API-key-protected gateways (#2063).

A local browser loading the bundled dashboard from loopback gets a per-process HttpOnly,
SameSite=Strict session cookie (never the real API key). Subsequent loopback requests carrying
that cookie authenticate to the gateway automatically without exposing the key to page JS or
storage. Remote callers, unauthenticated loopback scripts, wrong cookies, explicit wrong keys,
and cross-site origins are never authenticated by the cookie.
"""
import http.client
import json
import sys
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C.parent / "ui"))
import server as ui   # noqa: E402

API_KEY = "colibri-test-secret-key-2063"


class PeerServer(ThreadingHTTPServer):
    """reports `peer` as the caller's address, as a request from another machine would show"""
    peer = "127.0.0.1"

    def get_request(self):
        sock, addr = super().get_request()
        return sock, (self.peer, addr[1])


class GatewayStub(BaseHTTPRequestHandler):
    """minimal API-key-protected gateway recording headers and enforcing Bearer auth"""
    seen = []

    def log_message(self, *_args):
        pass

    def _authed(self):
        return self.headers.get("Authorization") == "Bearer " + API_KEY

    def _record(self):
        self.seen.append((self.command, self.path, dict(self.headers)))

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._record()
        if self.path == "/health":
            payload = {"status": "ok"}
            if self._authed():
                payload["arch"] = "stub"
            return self._send(200, payload)
        if not self._authed():
            return self._send(401, {"error": {"message": "Invalid or missing API key."}})
        return self._send(200, {"object": "list", "data": [{"id": "stub-model"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        self._record()
        if not self._authed():
            return self._send(401, {"error": {"message": "Invalid or missing API key."}})
        req = json.loads(raw)
        if req.get("stream"):
            chunk = json.dumps({
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "model": "stub-model",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            })
            sse = ("data: %s\n\ndata: [DONE]\n\n" % chunk).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)
            return
        return self._send(200, {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "stub-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


class LocalSessionAuthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (
            ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
            ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote,
            ui.Handler.api_key, ui.Handler.session_token,
        )
        cls.gw = ThreadingHTTPServer(("127.0.0.1", 0), GatewayStub)
        cls.gw_port = cls.gw.server_port
        threading.Thread(target=cls.gw.serve_forever, daemon=True).start()

        ui.Handler.backend = urllib.parse.urlparse("http://127.0.0.1:%d" % cls.gw_port)
        ui.Handler.models_backend = None
        ui.Handler.models = None
        ui.Handler.bind_host = "0.0.0.0"
        ui.Handler.allowed_hosts = ()
        ui.Handler.allow_remote = False
        ui.Handler.api_key = API_KEY
        ui.Handler.session_token = "tok-loopback-session-2063"

        cls.srv = PeerServer(("127.0.0.1", 0), ui.Handler)
        cls.port = cls.srv.server_port
        ui.Handler.port = cls.port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.gw.shutdown()
        cls.gw.server_close()
        (
            ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
            ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote,
            ui.Handler.api_key, ui.Handler.session_token,
        ) = cls.saved

    def setUp(self):
        GatewayStub.seen.clear()
        PeerServer.peer = "127.0.0.1"
        ui.Handler.api_key = API_KEY
        ui.Handler.allowed_hosts = ()

    def call(self, method, path, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = dict(headers or {})
            host = hdrs.pop("Host", "127.0.0.1:%d" % self.port)
            conn.putrequest(method, path, skip_host=True)
            conn.putheader("Host", host)
            if body is not None and not isinstance(body, bytes):
                body = json.dumps(body).encode()
                hdrs.setdefault("Content-Type", "application/json")
            if body is not None:
                hdrs["Content-Length"] = str(len(body))
            for k, v in hdrs.items():
                conn.putheader(k, v)
            conn.endheaders(body)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def _cookie_pair(self):
        status, headers, body = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertNotIn(API_KEY.encode(), body)
        sc = headers.get("Set-Cookie", "")
        self.assertIn("HttpOnly", sc)
        self.assertIn("SameSite=Strict", sc)
        self.assertIn("Path=/", sc)
        self.assertNotIn(API_KEY, sc)
        return sc.split(";", 1)[0]

    def test_loopback_dashboard_cookie_authenticates_api_and_strips_cookie_upstream(self):
        cookie = self._cookie_pair()

        status, _, data = self.call("GET", "/v1/models", headers={"Cookie": cookie})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["data"][0]["id"], "stub-model")
        # Gateway received Bearer auth, never the UI session cookie
        _, _, gw_hdrs = GatewayStub.seen[-1]
        self.assertEqual(gw_hdrs.get("Authorization"), "Bearer " + API_KEY)
        self.assertNotIn("Cookie", gw_hdrs)

        status, _, data = self.call("GET", "/health", headers={"Cookie": cookie})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data).get("arch"), "stub")

        status, _, data = self.call(
            "POST", "/v1/chat/completions",
            headers={"Cookie": cookie, "Origin": "http://127.0.0.1:%d" % self.port},
            body={"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "hi")

        status, _, data = self.call(
            "POST", "/v1/responses",
            headers={"Cookie": cookie, "Origin": "http://127.0.0.1:%d" % self.port},
            body={"model": "stub-model", "input": "hi"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["status"], "completed")

    def test_unauthenticated_and_wrong_cookie_remain_401(self):
        status, _, _ = self.call("GET", "/v1/models")
        self.assertEqual(status, 401)

        status, _, _ = self.call("GET", "/v1/models", headers={"Cookie": "coli_ui_session=wrong-token"})
        self.assertEqual(status, 401)

    def test_explicit_wrong_authorization_is_not_overridden_by_cookie(self):
        cookie = self._cookie_pair()
        status, _, _ = self.call(
            "GET", "/v1/models",
            headers={"Cookie": cookie, "Authorization": "Bearer wrong-key"},
        )
        self.assertEqual(status, 401)

    def test_remote_peer_never_gets_or_uses_session_cookie(self):
        cookie = self._cookie_pair()

        PeerServer.peer = "192.0.2.55"
        status, headers, _ = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertNotIn("Set-Cookie", headers)

        status, _, _ = self.call("GET", "/v1/models", headers={"Cookie": cookie})
        self.assertEqual(status, 401)

        status, _, _ = self.call(
            "POST", "/v1/chat/completions",
            headers={"Cookie": cookie},
            body={"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 401)

        # Even from a remote peer, an explicit valid API key still works
        status, _, _ = self.call(
            "GET", "/v1/models",
            headers={"Authorization": "Bearer " + API_KEY},
        )
        self.assertEqual(status, 200)

    def test_foreign_host_or_origin_does_not_use_session_cookie(self):
        cookie = self._cookie_pair()
        ui.Handler.allowed_hosts = ("evil.example",)

        status, _, _ = self.call(
            "GET", "/v1/models",
            headers={"Host": "evil.example:%d" % self.port, "Cookie": cookie},
        )
        self.assertEqual(status, 401)

        status, _, _ = self.call(
            "GET", "/v1/models",
            headers={"Origin": "https://evil.example", "Cookie": cookie},
        )
        self.assertEqual(status, 401)

    def test_no_cookie_issued_when_gateway_has_no_api_key(self):
        ui.Handler.api_key = ""
        status, headers, _ = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertNotIn("Set-Cookie", headers)


if __name__ == "__main__":
    unittest.main()
