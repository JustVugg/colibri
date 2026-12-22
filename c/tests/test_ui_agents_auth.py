"""ui/agents.py against a gateway that wants an API key (#3475): the model list is asked with
the key, and a refused key is said as such instead of "the server has no model X". The gateway
is a stub on a free port."""
import http.server
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

UI = Path(__file__).resolve().parent.parent.parent / "ui"
sys.path.insert(0, str(UI))
import agents  # noqa: E402


class _Gateway(http.server.BaseHTTPRequestHandler):
    key = "secret"
    seen = []

    def do_GET(self):
        self.seen.append(self.headers.get("Authorization"))
        if self.headers.get("Authorization") != "Bearer " + self.key:
            body, code = b'{"error": {"message": "bad key", "type": "authentication_error"}}', 401
        else:
            body, code = json.dumps({"data": [{"id": "q38", "context_length": 65536}]}).encode(), 200
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class GatewayKey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.backend = "http://127.0.0.1:%d" % cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_the_key_goes_with_the_model_list(self):
        self.assertEqual(agents._models(self.backend, "secret"), {"q38": 65536})
        self.assertEqual(_Gateway.seen[-1], "Bearer secret")

    def test_a_refused_key_is_not_a_missing_model(self):
        self.assertIsNone(agents._models(self.backend, ""))
        self.assertIsNone(agents._models(self.backend, "wrong"))
        info = {"agents": [{"id": "claude", "name": "Claude Code", "installed": True, "wired": True,
                            "where": "wsl", "path": "/usr/bin/claude"}], "win": {}, "wsl": {}}
        agents._last_launch[0] = 0.0
        with mock.patch.object(agents, "detect", lambda force=False: info):
            ok, msg = agents.launch("claude", "q38", "C:\\x", "", self.backend, "http://127.0.0.1:1")
            self.assertFalse(ok)
            self.assertIn("chiave API", msg)
            self.assertNotIn("non ha il modello", msg)
            ok, msg = agents.launch("claude", "q38", "C:\\x", "wrong", self.backend, "http://127.0.0.1:1")
            self.assertFalse(ok)
            self.assertIn("rifiuta la chiave", msg)


if __name__ == "__main__":
    unittest.main()
