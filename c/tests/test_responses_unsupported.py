"""POST /v1/responses must reject unsupported stateful/file parameters with
400 unsupported_parameter rather than silently dropping history (#3340)."""
import http.client
import importlib.util
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

C = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("responses_unsupported_shim", C.parent / "ui" / "responses_shim.py")
shim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shim)


class _ProxyHandler(BaseHTTPRequestHandler):
    backend = None

    def do_POST(self):
        if self.path == "/v1/responses":
            shim.serve(self, self.backend)

    def log_message(self, *a):
        pass


class ResponsesUnsupportedParamsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ProxyHandler.backend = urlparse("http://127.0.0.1:1")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
        cls.port = cls.srv.server_port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def _post(self, payload):
        body = json.dumps(payload).encode()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("POST", "/v1/responses", body=body,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read())
        finally:
            conn.close()

    def test_unsupported_stateful_and_file_fields_return_400(self):
        cases = (
            ("previous_response_id", {"model": "m", "previous_response_id": "resp_1", "input": "next?"}),
            ("conversation", {"model": "m", "conversation": "conv_1", "input": "next?"}),
            ("input", {"model": "m", "input": [{"type": "item_reference", "id": "item_1"}]}),
            ("input", {"model": "m", "input": [{"type": "input_file", "file_id": "file_1"}]}),
            ("input", {"model": "m", "input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file_1"}]}]}),
        )
        for param, payload in cases:
            with self.subTest(param=param, payload=payload):
                status, data = self._post(payload)
                self.assertEqual(status, 400)
                self.assertEqual(data["error"]["code"], "unsupported_parameter")
                self.assertEqual(data["error"]["param"], param)

    def test_stateless_codex_request_translates_normally(self):
        chat, custom = shim.to_chat({
            "model": "m",
            "store": False,
            "input": [{"role": "user", "content": "hello"}],
        })
        self.assertEqual(chat["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(custom, set())


if __name__ == "__main__":
    unittest.main()
