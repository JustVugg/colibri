"""win_roots.py: a chain the store lacks, asked of Windows, then the request again (#3673).

On Windows the Python that runs colibri trusts the roots in Windows' store and only those, and
Windows adds a root only when something verifying through Windows asks for it: huggingface.co
failed with "unable to get local issuer certificate" on a machine that had never asked for
Amazon's roots. The handler asks Windows' chain builder and, when it ends in a root Windows
trusts, tries again with that chain's certificates.

Windows itself is not here: ask_windows is replaced by one that answers with a test root, and a
local HTTPS server presents a certificate that root signed (made with the openssl command; the
tests skip without it). What is checked is the handler around Windows' answer:
  - a chain that stops short of the store is asked about, and the request goes through after;
  - an answer of "not trusted" leaves the error as it was;
  - any other certificate error (a name that does not match) is not asked about at all;
  - install() changes nothing off Windows.
"""
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import win_roots  # noqa: E402

OPENSSL = shutil.which("openssl")


def _run(*args, cwd):
    subprocess.run([OPENSSL, *args], cwd=cwd, check=True, capture_output=True, timeout=60)


class _Hello(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "5")
        self.end_headers()
        self.wfile.write(b"hello")

    def log_message(self, *args):
        pass


@unittest.skipUnless(OPENSSL, "the openssl command makes the test certificates")
class AskWindowsHandlerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = Path(cls._tmp.name)
        (d / "ext.cnf").write_text(
            "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n"
            "extendedKeyUsage=serverAuth\nsubjectAltName=IP:127.0.0.1\n"
            "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid,issuer\n", encoding="utf-8")
        _run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "root.key", "-out", "root.pem",
             "-days", "2", "-subj", "/CN=colibri test root", "-addext", "basicConstraints=critical,CA:TRUE",
             "-addext", "keyUsage=critical,keyCertSign,cRLSign", cwd=d)
        _run("req", "-newkey", "rsa:2048", "-nodes", "-keyout", "server.key", "-out", "server.csr",
             "-subj", "/CN=127.0.0.1", cwd=d)
        _run("x509", "-req", "-in", "server.csr", "-CA", "root.pem", "-CAkey", "root.key", "-CAcreateserial",
             "-out", "server.pem", "-days", "2", "-extfile", "ext.cnf", cwd=d)
        cls.root_der = ssl.PEM_cert_to_DER_cert((d / "root.pem").read_text(encoding="ascii"))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(d / "server.pem", d / "server.key")   # the server's own only, as many send
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Hello)
        cls.server.socket = context.wrap_socket(cls.server.socket, server_side=True)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def fetch(self, host, answer):
        """GET over a fresh opener with the handler, Windows answering `answer`; the asks it made."""
        asked = []

        def ask(h, port=443, timeout=20, connect=None):
            asked.append((h, port))
            return answer

        opener = urllib.request.build_opener(win_roots.AskWindowsHTTPSHandler)
        with mock.patch.object(win_roots, "ask_windows", ask):
            with opener.open(f"https://{host}:{self.port}/", timeout=20) as response:
                return response.read(), asked

    def test_a_chain_windows_trusts_goes_through(self):
        body, asked = self.fetch("127.0.0.1", [self.root_der])
        self.assertEqual(body, b"hello")
        self.assertEqual(asked, [("127.0.0.1", self.port)])

    def test_a_chain_windows_does_not_trust_stays_refused(self):
        with self.assertRaises(urllib.error.URLError) as caught:
            self.fetch("127.0.0.1", [])
        self.assertTrue(win_roots.missing_issuer(caught.exception))

    def test_through_a_proxy_nothing_is_asked(self):
        """the question's own connection would go around the proxy: not made"""
        asked = []

        def ask(h, port=443, timeout=20, connect=None):
            asked.append(h)
            return [self.root_der]

        def through_proxy(req):
            req.set_proxy("127.0.0.1:%d" % self.port, "https")   # what ProxyHandler does for HTTPS_PROXY
            error = ssl.SSLCertVerificationError("certificate verify failed")
            error.verify_code = 20
            raise urllib.error.URLError(error)

        req = urllib.request.Request(f"https://127.0.0.1:{self.port}/")
        with mock.patch.object(win_roots, "ask_windows", ask):
            with self.assertRaises(urllib.error.URLError):
                win_roots.open_asking_windows(mock.Mock(_context=None), req, through_proxy)
        self.assertEqual(asked, [])

    def test_a_question_that_goes_wrong_retries_nothing(self):
        with mock.patch.object(win_roots, "sys", types.SimpleNamespace(platform="win32")), \
             mock.patch.object(win_roots, "_asked", set()), \
             mock.patch.object(win_roots, "_server_certificates", side_effect=RuntimeError("anything")):
            self.assertEqual(win_roots.ask_windows("example.org"), [])
            self.assertEqual(win_roots.ask_windows(None), [])   # no name: no connection to this machine

    def test_the_question_waits_as_the_request_does(self):
        req = urllib.request.Request("https://example.org/")
        self.assertEqual(win_roots._ask_timeout(req), 20)
        req.timeout = 10
        self.assertEqual(win_roots._ask_timeout(req), 10)
        req.timeout = 600
        self.assertEqual(win_roots._ask_timeout(req), 20)

    def test_another_certificate_error_is_not_asked_about(self):
        asked = []

        def ask(h, port=443, timeout=20, connect=None):
            asked.append(h)
            return [self.root_der]

        context = ssl.create_default_context()
        context.load_verify_locations(cadata=self.root_der)   # trusted, but the certificate names 127.0.0.1 only
        opener = urllib.request.build_opener(win_roots.AskWindowsHTTPSHandler(context=context))
        with mock.patch.object(win_roots, "ask_windows", ask):
            with self.assertRaises(urllib.error.URLError) as caught:
                opener.open(f"https://localhost:{self.port}/", timeout=20)
        self.assertFalse(win_roots.missing_issuer(caught.exception))
        self.assertEqual(asked, [])


class PageReaderTest(unittest.TestCase):
    """The chat's page reader (ui/web.py) connects to public addresses only, its redirects checked: the
    connection Windows' question needs is made the same way, and through a proxy nothing is asked."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "ui"))
        import web
        cls.web = web

    def open(self, req, answer):
        asked, tries = [], []

        def ask(h, port=443, timeout=20, connect=None):
            asked.append((h, port, connect))
            return answer

        def once(handler, request):
            tries.append(request.full_url)
            if len(tries) == 1:
                error = ssl.SSLCertVerificationError("certificate verify failed")
                error.verify_code = 20
                raise urllib.error.URLError(error)
            return "the page"

        handler = self.web._PublicHTTPSHandler()
        handler._context = mock.Mock()
        with mock.patch.object(win_roots, "ask_windows", ask), \
             mock.patch.object(urllib.request.HTTPSHandler, "https_open", once):
            try:
                return handler.https_open(req), asked, tries, handler._context
            except urllib.error.URLError:
                return None, asked, tries, handler._context

    def test_asked_over_the_public_connection(self):
        page, asked, tries, context = self.open(urllib.request.Request("https://example.org/a"), [b"root"])
        self.assertEqual(page, "the page")
        self.assertEqual(asked, [("example.org", 443, self.web._connect_public)])
        self.assertEqual(len(tries), 2)
        context.load_verify_locations.assert_called_once_with(cadata=b"root")

    def test_through_a_proxy_nothing_is_asked(self):
        req = urllib.request.Request("https://example.org/a")
        req.set_proxy("proxy.example:3128", "http")   # a CONNECT tunnel: the proxy reaches the site
        page, asked, tries, context = self.open(req, [b"root"])
        self.assertIsNone(page)
        self.assertEqual(asked, [])
        self.assertEqual(len(tries), 1)


class InstallTest(unittest.TestCase):
    def test_nothing_changes_off_windows(self):
        with mock.patch.object(win_roots, "sys", types.SimpleNamespace(platform="linux")), \
             mock.patch.object(win_roots, "_installed", False), \
             mock.patch.object(urllib.request, "install_opener") as install_opener:
            win_roots.install()
        install_opener.assert_not_called()
        with mock.patch.object(win_roots, "sys", types.SimpleNamespace(platform="linux")), \
             mock.patch.object(win_roots, "_server_certificates", side_effect=AssertionError("no connection")):
            self.assertEqual(win_roots.ask_windows("example.com"), [])

    def test_on_windows_the_default_opener_takes_the_handler(self):
        # the module's own view of the platform: urllib's context still loads this system's roots
        with mock.patch.object(win_roots, "sys", types.SimpleNamespace(platform="win32")), \
             mock.patch.object(win_roots, "_installed", False), \
             mock.patch.object(urllib.request, "install_opener") as install_opener:
            win_roots.install()
            win_roots.install()   # once
        install_opener.assert_called_once()
        handlers = install_opener.call_args[0][0].handlers
        self.assertTrue(any(isinstance(h, win_roots.AskWindowsHTTPSHandler) for h in handlers))

    def test_which_errors_are_a_missing_issuer(self):
        def error(code):
            e = ssl.SSLCertVerificationError("certificate verify failed")
            e.verify_code = code
            return urllib.error.URLError(e)
        for code in (2, 19, 20):
            self.assertTrue(win_roots.missing_issuer(error(code)), code)
        for code in (10, 18, 62):   # expired, self-signed server, another name
            self.assertFalse(win_roots.missing_issuer(error(code)), code)
        self.assertFalse(win_roots.missing_issuer(urllib.error.URLError(OSError("refused"))))


if __name__ == "__main__":
    unittest.main()
