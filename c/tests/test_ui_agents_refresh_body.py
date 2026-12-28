"""ui/server.py: POST /agents/refresh reads the body the page sends (#3509).

The page posts '{}' to /agents/refresh. The handler speaks HTTP/1.1 with keep-alive, so a body
it leaves unread becomes the start of the next request line ('{}GET /health ...') and that
request fails with 501.
"""
import http.client
import sys
import threading
import unittest
import urllib.parse
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C.parent / "ui"))
import server as ui   # noqa: E402


class AgentsRefreshBodyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = (ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
                     ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote)
        ui.Handler.backend = urllib.parse.urlparse("http://127.0.0.1:9")
        ui.Handler.models_backend = None
        ui.Handler.models = None
        ui.Handler.bind_host = "127.0.0.1"
        ui.Handler.allowed_hosts = ()
        ui.Handler.allow_remote = False
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
        cls.port = cls.srv.server_port
        ui.Handler.port = cls.port
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        (ui.Handler.backend, ui.Handler.models_backend, ui.Handler.models, ui.Handler.port,
         ui.Handler.bind_host, ui.Handler.allowed_hosts, ui.Handler.allow_remote) = cls.saved

    def test_next_request_on_the_connection_is_not_corrupted(self):
        host = "127.0.0.1:%d" % self.port
        with mock.patch.object(ui.agents, "detect", lambda force=False: {"agents": []}):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request("POST", "/agents/refresh", body=b"{}", headers={
                    "Host": host, "X-Colibri-UI": "1", "Content-Type": "application/json"})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 200)
                # same keep-alive connection, as the page's /health poll
                conn.request("GET", "/agents", headers={"Host": host})
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 200, "the unread '{}' was taken for the next request line")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
