"""ui/agents.py against a gateway that wants an API key (#3475): the model list is asked with
the key, and a refused key is said as such instead of "the server has no model X". The gateway
is a stub on a free port."""
import http.server
import json
import os
import subprocess
import sys
import tempfile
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


class KeyCharacters(unittest.TestCase):
    """#3577: a gateway key from `openssl rand -base64 32` (+, /, =) reaches the gateway and the
    agent's script intact; what a script would read as syntax is still refused"""
    KEY = "s3cr3t+key/x=="

    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.backend = "http://127.0.0.1:%d" % cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def launch(self, key):
        info = {"agents": [{"id": "claude", "name": "Claude Code", "installed": True, "wired": True,
                            "where": "wsl", "path": "/usr/bin/claude"}], "win": {}, "wsl": {}}
        agents._last_launch[0] = 0.0
        with mock.patch.object(agents, "detect", lambda force=False: info), \
                mock.patch.object(agents, "_wslpath", lambda p, to_unix=True: None):
            return agents.launch("claude", "q38", "C:\\x", key, self.backend, "http://127.0.0.1:1")

    def test_a_base64_key_reaches_the_gateway(self):
        with mock.patch.object(_Gateway, "key", self.KEY):
            ok, msg = self.launch(self.KEY)
        self.assertFalse(ok)
        self.assertIn("cartella", msg)   # past the key and the model list: the folder is next
        self.assertEqual(_Gateway.seen[-1], "Bearer " + self.KEY)

    def test_script_syntax_is_still_refused(self):
        for key in ("a b", 'a"b', "50%", "a'b", "a&b", "a\nb", "k" * 201):
            with self.subTest(key=key):
                before = len(_Gateway.seen)
                ok, msg = self.launch(key)
                self.assertFalse(ok)
                self.assertIn("chiave API non valida", msg)
                self.assertEqual(len(_Gateway.seen), before)   # never sent anywhere

    def plan(self):
        return agents._plan("claude", "wsl", "q38", 65536, self.KEY, self.backend, "http://127.0.0.1:1")

    @unittest.skipIf(os.name == "nt", "WSL's home folder is a Linux path")
    def test_the_wsl_script_carries_the_key_unchanged(self):
        env, argv = self.plan()
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.dict(os.environ, {"HOME": home}), mock.patch.object(agents, "ON_WIN", False), \
                    mock.patch.object(agents, "_start", lambda *a: (True, None)):
                ok, msg = agents._open_wsl("claude", "/usr/bin/claude", argv, env, home, "t", "b", {}, {})
            self.assertTrue(ok, msg)
            with open(os.path.join(home, ".cache", "colibri-agents", "claude.sh"), encoding="utf-8") as f:
                exports = "".join(line for line in f if line.startswith("export "))
            out = subprocess.run(["bash", "-c", exports + 'printf %s "$ANTHROPIC_AUTH_TOKEN"'],
                                 capture_output=True, text=True, check=True).stdout
            self.assertEqual(out, self.KEY)

    def test_the_windows_script_carries_the_key_unchanged(self):
        env, argv = self.plan()
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.object(agents, "_win_dir", lambda win: ("C:\\T", home)), \
                    mock.patch.object(agents, "_start", lambda *a: (True, None)):
                ok, msg = agents._open_windows("claude", "C:\\bin\\claude.cmd", argv, env, "C:\\x", "t", "b", {})
            self.assertTrue(ok, msg)
            with open(os.path.join(home, "claude.cmd"), encoding="utf-8") as f:
                self.assertIn('set "ANTHROPIC_AUTH_TOKEN=%s"\n' % self.KEY, f.read())


if __name__ == "__main__":
    unittest.main()
