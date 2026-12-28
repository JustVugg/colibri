"""ui/server.py and ui/responses_shim.py: a request body's framing, by the gateway's rule (#3381).

Neither file decodes Transfer-Encoding, and a body read by a guessed length leaves bytes that the
kept-alive connection parses as the next request. So every body-reading site answers 400 and closes
the connection for any Transfer-Encoding, more than one Content-Length, or one that is not digits
(abc raised ValueError, -1 blocked on rfile.read(-1)), and never reaches the gateway with it.
"""
import contextlib
import http.client
import io
import json
import socket
import sys
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C.parent / "ui"))
import server as ui   # noqa: E402


class Gateway(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *_args):
        pass

    def do_POST(self):
        self.seen.append(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        body = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                                        "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Models:
    """ui/models.py's interface, enough for /models/ to read its body"""
    def handle(self, method, path, query, body):
        return 200, {"read": len(body)}

    def gateway_proc(self):
        return None


class BodyLengthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
                     ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote, ui.Handler.api_key)
        cls.gw = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        threading.Thread(target=cls.gw.serve_forever, daemon=True).start()
        ui.Handler.backend = urllib.parse.urlparse("http://127.0.0.1:%d" % cls.gw.server_port)
        ui.Handler.models_backend = None
        ui.Handler.models = Models()
        ui.Handler.bind_host = "127.0.0.1"
        ui.Handler.allowed_hosts = ()
        ui.Handler.allow_remote = False
        ui.Handler.api_key = ""
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
        cls.port = ui.Handler.port = cls.srv.server_port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        for s in (cls.srv, cls.gw):
            s.shutdown()
            s.server_close()
        (ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
         ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote, ui.Handler.api_key) = cls.saved

    def setUp(self):
        Gateway.seen.clear()

    def raw(self, path, framing, body):
        """one request with the given framing headers, read to EOF (a 5 s timeout fails a hang)"""
        head = ("POST %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                "X-Colibri-UI: 1\r\n%s\r\n" % (path, self.port, "".join(h + "\r\n" for h in framing)))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(head.encode() + body)
            data = b""
            while True:
                chunk = s.recv(65536)   # socket.timeout here: the server kept the connection open
                if not chunk:
                    break
                data += chunk
        return data, err.getvalue()

    PATHS = ("/v1/chat/completions", "/v1/responses", "/agents/launch", "/doc/extract", "/models/use")
    BODY = b'{"model":"m","messages":[],"input":"hi"}'
    BAD = (
        (["Transfer-Encoding: chunked"], b"%x\r\n%s\r\n0\r\n\r\n" % (len(BODY), BODY)),
        (["Transfer-Encoding: chunked", "Content-Length: %d" % len(BODY)], BODY),
        (["Content-Length: abc"], BODY),
        (["Content-Length: -1"], BODY),
        (["Content-Length: +%d" % len(BODY)], BODY),
        (["Content-Length: %d" % len(BODY), "Content-Length: %d" % len(BODY)], BODY),
    )

    def test_bad_framing_is_refused_with_400_and_the_connection_closed(self):
        for path in self.PATHS:
            for framing, body in self.BAD:
                with self.subTest(path=path, framing=framing):
                    data, err = self.raw(path, framing, body)
                    self.assertTrue(data.startswith(b"HTTP/1.1 400 "), data[:200])
                    self.assertEqual(data.count(b"HTTP/1.1 "), 1, data)   # nothing parsed as a next request
                    self.assertNotIn("Traceback", err)
                    self.assertEqual(Gateway.seen, [])

    def test_a_good_content_length_still_works_on_a_kept_alive_connection(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            for path in ("/v1/chat/completions", "/v1/chat/completions", "/models/use"):
                conn.request("POST", path, body=self.BODY, headers={
                    "Host": "127.0.0.1:%d" % self.port, "Content-Type": "application/json", "X-Colibri-UI": "1"})
                resp = conn.getresponse()
                data = resp.read()
                self.assertEqual(resp.status, 200, data)
                if path == "/models/use":
                    self.assertEqual(json.loads(data), {"read": len(self.BODY)})
                else:
                    names = [k.lower() for k, _ in resp.getheaders()]
                    self.assertEqual(names.count("server"), 1, names)   # the upstream's not added to ours
                    self.assertEqual(names.count("date"), 1, names)
        finally:
            conn.close()
        self.assertEqual(Gateway.seen, [self.BODY, self.BODY])

    def test_no_body_is_still_a_length_of_zero(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("POST", "/doc/extract", headers={"X-Colibri-UI": "1"})
            resp = conn.getresponse()
            self.assertEqual((resp.status, json.loads(resp.read())), (400, {"error": "file vuoto"}))
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
