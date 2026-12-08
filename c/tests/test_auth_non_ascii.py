"""Non-ASCII Authorization / x-api-key / session cookie headers must never crash
hmac.compare_digest with TypeError (#3338)."""
import http.client
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C))
sys.path.insert(0, str(C.parent / "ui"))

from openai_server import APIServer   # noqa: E402
import server as ui                 # noqa: E402


class _FakeEngine:
    model_id = "colibri"
    tiers = None
    hwinfo = None

    def live_snapshot(self):
        return []


class AuthNonAsciiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = APIServer(("127.0.0.1", 0), _FakeEngine(), "colibri", "secret", 64)
        cls.port = cls.srv.server_port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def _raw_call(self, method, path, headers, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.putrequest(method, path)
            for k, v in headers.items():
                conn.putheader(k, v)
            if body is not None:
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders(body)
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read())
        finally:
            conn.close()

    def test_non_ascii_headers_do_not_crash_get_or_post(self):
        for hdr in (
            {"x-api-key": "sécret"},
            {"Authorization": "Bearer sécret"},
        ):
            with self.subTest(hdr=hdr):
                status, data = self._raw_call("GET", "/health", hdr)
                self.assertEqual(status, 200)
                self.assertEqual(data, {"status": "ok"})

                status, pdata = self._raw_call("GET", "/profile", hdr)
                self.assertEqual(status, 200)
                self.assertEqual(pdata, {"seq": 0, "turns": []})

                status, _ = self._raw_call("GET", "/v1/models", hdr)
                self.assertEqual(status, 401)

                status, _ = self._raw_call("POST", "/v1/chat/completions", hdr, b"{}")
                self.assertEqual(status, 401)

    def test_non_ascii_configured_api_key_works(self):
        saved = self.srv.api_key
        self.srv.api_key = "clé-secrète"
        try:
            status, _ = self._raw_call("GET", "/v1/models", {"x-api-key": "wrong"})
            self.assertEqual(status, 401)
            status, _ = self._raw_call("GET", "/v1/models", {"x-api-key": "clé-secrète"})
            self.assertEqual(status, 200)
        finally:
            self.srv.api_key = saved

    def test_ui_non_ascii_session_cookie_returns_none(self):
        handler = ui.Handler.__new__(ui.Handler)
        handler.headers = {"Cookie": f"{ui.SESSION_COOKIE}=séssion", "Host": "127.0.0.1:8790"}
        handler.client_address = ("127.0.0.1", 12345)
        handler.session_token = "ascii-token"
        handler.api_key = "k"
        handler.models = None
        handler.backend = None
        self.assertIsNone(handler._session_auth_header())


if __name__ == "__main__":
    unittest.main()
