"""CPU-only tests for the HTTP model gateway edge (model_gateway.py).

Uses fake supervisors/backends with in-process loopback HTTP upstreams, raw
sockets for SSE/disconnect checks, and one integration test with the real
ModelSupervisor + ServeBackendFactory launching a tiny stdlib fake child.
No real models, weights, GPU, or external network are used.
"""

import http.client
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_backend import ServeBackend, ServeBackendFactory
from model_gateway import (
    ALLOWED_POST_PATHS,
    create_gateway_server,
    health_payload,
    model_entry,
)
from model_manager import (
    AcquireCancelledError,
    ModelLoadError,
    ModelSupervisor,
    QueueFullError,
    QueueTimeoutError,
    ShuttingDownError,
)
from model_registry import ModelRegistry, ModelSpec


class FakeLease:
    def __init__(self, model_id, events):
        self.model_id = model_id
        self.events = events
        self.released = False
        self.release_calls = 0
        self.events.append(("lease_acquired", model_id))

    def release(self):
        if not self.released:
            self.released = True
            self.release_calls += 1
            self.events.append(("lease_released", self.model_id))


class FakeSupervisor:
    def __init__(self, events=None):
        self.events = events if events is not None else []
        self.acquire_calls = []
        self.leases = []
        self.acquire_error = None
        self.state = "EMPTY"
        self.active_model = None
        self.last_error = None
        self.active_leases = 0
        self.queued = 0
        self.status_calls = 0
        self.shutdown_calls = 0
        self.shutdown_event = threading.Event()
        self.backend = None

    def status(self):
        self.status_calls += 1
        return {
            "state": self.state,
            "resident": self.active_model,
            "last_error": self.last_error,
            "active_leases": self.active_leases,
            "queued": self.queued,
        }

    def acquire(self, model_id, cancel_event=None):
        self.acquire_calls.append((model_id, cancel_event))
        self.events.append(("acquire", model_id))
        error = self.acquire_error
        if callable(error):
            error = error(model_id, cancel_event)
        if isinstance(error, BaseException):
            raise error
        lease = FakeLease(model_id, self.events)
        self.leases.append(lease)
        return lease

    def shutdown(self):
        self.shutdown_calls += 1
        self.events.append(("shutdown",))
        self.shutdown_event.set()


class FakeBackend:
    def __init__(self, model_id, port, api_key):
        self.model_id = model_id
        self.port = port
        self.api_key = api_key


class Upstream:
    """In-process loopback HTTP server acting as a model child."""

    def __init__(self, responder):
        self.responder = responder
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                outer.requests.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "raw_headers": list(self.headers.items()),
                    "body": body,
                })
                try:
                    outer.responder(self, body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(2.0)


class Response:
    def __init__(self, status, headers, body):
        self.status = status
        self.headers = headers
        self.body = body

    def header(self, name):
        lower = name.lower()
        for key, value in self.headers:
            if key.lower() == lower:
                return value
        return None

    def json(self):
        return json.loads(self.body.decode("utf-8"))


def make_spec(model_id, context=8192, enabled=True):
    return ModelSpec(
        id=model_id,
        path=f"/fake/models/{model_id}",
        enabled=enabled,
        context=context,
        max_context=262144,
        family_id="qwen36",
    )


def make_registry(*specs):
    return ModelRegistry(entries=list(specs), roots=("/fake/models",))


def wait_until(predicate, timeout=3.0, message="condition not reached"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message)


def send_json(handler, status, payload, headers=None):
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(data)
    handler.wfile.flush()


def raw_post(port, path, body, headers=None):
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    lines = [
        f"POST {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        f"Content-Length: {len(body)}",
    ]
    for name, value in (headers or {}).items():
        lines.append(f"{name}: {value}")
    request = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
    sock.sendall(request)
    return sock


def recv_until(sock, marker, timeout=5.0):
    sock.settimeout(timeout)
    data = b""
    while marker not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
    return data


def split_headers(data):
    head, _, rest = data.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1]) if lines and lines[0] else None
    headers = []
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers.append((name.strip(), value.strip()))
    return status, headers, rest


def header_value(headers, name):
    lower = name.lower()
    for key, value in headers:
        if key.lower() == lower:
            return value
    return None


class GatewayTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="model_gateway_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.events = []
        self.supervisor = FakeSupervisor(self.events)
        self.registry = make_registry(
            make_spec("model-a", context=8192),
            make_spec("model-b", context=16384),
            make_spec("model-c", context=4096, enabled=False),
        )
        self.backends = {}
        self.upstreams = []
        self.api_key = "edge-secret"
        self.server = None
        self.thread = None

    def start_gateway(self, **options):
        options.setdefault("api_key", self.api_key)
        options.setdefault("port", 0)
        options.setdefault("disconnect_poll_interval", 0.02)
        options.setdefault("upstream_timeout", 5.0)
        options.setdefault("backend_provider",
                           lambda model_id: self.backends.get(model_id))
        self.server = create_gateway_server(
            self.registry, self.supervisor, **options)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_gateway)

    def _stop_gateway(self):
        for upstream in self.upstreams:
            upstream.close()
        self.upstreams.clear()
        if self.server is not None:
            try:
                self.server.shutdown()
            except Exception:
                pass
            try:
                self.server.server_close()
            except Exception:
                pass
        if self.thread is not None:
            self.thread.join(2.0)

    def add_upstream(self, responder, model_id="model-a", api_key="child-key"):
        upstream = Upstream(responder)
        self.upstreams.append(upstream)
        self.backends[model_id] = FakeBackend(model_id, upstream.port, api_key)
        return upstream

    def request(self, method, path, body=None, headers=None, timeout=5.0,
                port=None):
        conn = http.client.HTTPConnection(
            "127.0.0.1", port or self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            data = response.read()
            return Response(response.status, response.getheaders(), data)
        finally:
            conn.close()

    def post_json(self, path, payload, headers=None, model=None):
        body = json.dumps(payload).encode("utf-8")
        merged = {"Content-Type": "application/json"}
        merged.update(headers or {})
        return self.request("POST", path, body=body, headers=merged)


class AuthListingHealthTest(GatewayTestBase):
    def test_auth_listing_health_and_no_allocation(self):
        self.start_gateway()
        auth = {"Authorization": "Bearer edge-secret"}

        # Public health always exposes resident/state; error text is gated.
        health = self.request("GET", "/health")
        self.assertEqual(health.status, 200)
        public_payload = health.json()
        self.assertEqual(public_payload["status"], "ok")
        self.assertIsNone(public_payload["resident"])
        self.assertEqual(public_payload["state"], "idle")
        self.assertNotIn("last_error", public_payload)
        detail = self.request("GET", "/health", headers=auth)
        self.assertEqual(detail.status, 200)
        payload = detail.json()
        self.assertEqual(payload["resident"], None)
        self.assertEqual(payload["state"], "idle")
        self.assertIsNone(payload["last_error"])
        self.assertEqual(self.supervisor.acquire_calls, [])

        unauth = self.request("GET", "/v1/models")
        self.assertEqual(unauth.status, 401)
        self.assertEqual(unauth.json()["error"]["code"], "invalid_api_key")
        self.assertEqual(unauth.json()["error"]["type"],
                         "authentication_error")
        bad_post = self.request(
            "POST", "/v1/chat/completions", body=b"{bad",
            headers={"Content-Type": "application/json"})
        self.assertEqual(bad_post.status, 401)
        self.assertEqual(self.supervisor.acquire_calls, [])

        models = self.request("GET", "/v1/models", headers=auth)
        self.assertEqual(models.status, 200)
        body = models.json()
        self.assertEqual(body["object"], "list")
        data = body["data"]
        self.assertEqual([entry["id"] for entry in data],
                         ["model-a", "model-b"])
        self.assertEqual(data[0]["object"], "model")
        self.assertEqual(data[0]["context_length"], 8192)
        self.assertEqual(data[0]["max_model_len"], 8192)
        self.assertEqual(data[1]["context_length"], 16384)
        self.assertEqual(data[1]["max_model_len"], 16384)
        self.assertNotIn("model-c", [entry["id"] for entry in data])

        by_xkey = self.request(
            "GET", "/v1/models", headers={"x-api-key": "edge-secret"})
        self.assertEqual(by_xkey.status, 200)

        one = self.request("GET", "/v1/models/model-a", headers=auth)
        self.assertEqual(one.status, 200)
        self.assertEqual(one.json()["id"], "model-a")
        self.assertEqual(one.json()["context_length"], 8192)
        self.assertEqual(one.json()["max_model_len"], 8192)

        missing = self.request("GET", "/v1/models/model-c", headers=auth)
        self.assertEqual(missing.status, 404)
        err = missing.json()["error"]
        self.assertEqual(err["code"], "model_not_found")
        self.assertEqual(err["param"], "model")

        self.supervisor.state = "READY"
        self.supervisor.active_model = "model-a"
        self.supervisor.last_error = "last boom"
        self.supervisor.active_leases = 2
        health = self.request("GET", "/health", headers=auth)
        self.assertEqual(health.status, 200)
        payload = health.json()
        self.assertEqual(payload["resident"], "model-a")
        self.assertEqual(payload["state"], "ready")
        self.assertEqual(payload["last_error"], "last boom")
        self.assertEqual(payload["active_leases"], 2)
        public = self.request("GET", "/health")
        public_payload = public.json()
        self.assertEqual(public_payload["status"], "ok")
        self.assertEqual(public_payload["resident"], "model-a")
        self.assertEqual(public_payload["state"], "ready")
        self.assertNotIn("last_error", public_payload)
        self.assertEqual(self.supervisor.acquire_calls, [])

        self.supervisor.state = "DRAINING"
        payload = health_payload(self.supervisor)
        self.assertEqual(payload["state"], "switching")
        self.assertEqual(health_payload(FakeSupervisor())["state"], "idle")

    def test_non_loopback_without_key_refused(self):
        for host in ("0.0.0.0", "192.168.1.50", ""):
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    create_gateway_server(
                        self.registry, self.supervisor, host=host, port=0,
                        api_key=None)
        with self.assertRaises(ValueError):
            create_gateway_server(
                self.registry, self.supervisor, host="0.0.0.0", port=0,
                api_key="")

    def test_loopback_without_key_allows_requests(self):
        self.start_gateway(api_key=None)
        models = self.request("GET", "/v1/models")
        self.assertEqual(models.status, 200)
        health = self.request("GET", "/health")
        payload = health.json()
        self.assertEqual(payload["status"], "ok")
        self.assertIsNone(payload["resident"])
        self.assertEqual(payload["state"], "idle")
        self.assertNotIn("last_error", payload)
        unknown = self.request("POST", "/v1/chat/completions",
                               body=b'{"model":"nope"}')
        self.assertEqual(unknown.status, 404)

    def test_host_guard_before_auth_and_allowed_hosts(self):
        self.start_gateway(allowed_hosts=("gateway.internal",))
        auth = {"Authorization": "Bearer edge-secret"}
        evil = self.request("GET", "/v1/models",
                            headers={**auth, "Host": "evil.example"})
        self.assertEqual(evil.status, 403)
        self.assertEqual(evil.json()["error"]["code"], "forbidden")
        self.assertEqual(self.supervisor.acquire_calls, [])

        # Host guard runs before auth/body on POST as well.
        evil_post = self.request(
            "POST", "/v1/chat/completions", body=b"{bad",
            headers={"Host": "evil.example", "Content-Type": "text/plain"})
        self.assertEqual(evil_post.status, 403)
        self.assertEqual(evil_post.json()["error"]["code"], "forbidden")

        allowed = self.request(
            "GET", "/v1/models",
            headers={**auth, "Host": "gateway.internal:8123"})
        self.assertEqual(allowed.status, 200)

    def test_origin_guard_blocks_text_plain_browser_post(self):
        self.start_gateway()
        auth = {"Authorization": "Bearer edge-secret",
                "Content-Type": "text/plain"}
        body = b'{"model": "model-a", "messages": []}'
        # Cross-site browser text/plain POST is refused before auth/body work.
        for headers in (
                {"Origin": "https://evil.example",
                 "Content-Type": "text/plain"},
                {**auth, "Origin": "https://evil.example"}):
            with self.subTest(headers=headers):
                response = self.request(
                    "POST", "/v1/chat/completions", body=body,
                    headers=headers)
                self.assertEqual(response.status, 403)
                error = response.json()["error"]
                self.assertEqual(error["code"], "forbidden")
                self.assertIn("Origin", error["message"])
        self.assertEqual(self.supervisor.acquire_calls, [])
        self.assertEqual(self.supervisor.leases, [])

    def test_allowed_origin_and_same_origin_proxy_without_origin_upstream(self):
        sent = []

        def responder(handler, body):
            send_json(handler, 200, {"ok": True})

        upstream = self.add_upstream(responder, api_key="child-key")
        self.start_gateway(
            cors_origins=("https://trusted.example",))
        body = b'{"model": "model-a", "messages": []}'
        trusted = self.request(
            "POST", "/v1/chat/completions", body=body,
            headers={"Authorization": "Bearer edge-secret",
                     "Origin": "https://trusted.example",
                     "Content-Type": "text/plain"})
        self.assertEqual(trusted.status, 200, trusted.body)
        self.assertEqual(trusted.header("Access-Control-Allow-Origin"),
                         "https://trusted.example")
        self.assertEqual(trusted.json(), {"ok": True})

        same_origin = self.request(
            "POST", "/v1/chat/completions", body=body,
            headers={"Authorization": "Bearer edge-secret",
                     "Origin": f"http://127.0.0.1:{self.port}",
                     "Content-Type": "text/plain"})
        self.assertEqual(same_origin.status, 200, same_origin.body)
        self.assertEqual(len(upstream.requests), 2)
        for recorded in upstream.requests:
            self.assertNotIn("origin", recorded["headers"])
            self.assertEqual(recorded["headers"]["authorization"],
                             "Bearer child-key")
            self.assertEqual(recorded["body"], body)
        self.assertEqual(len(self.supervisor.leases), 2)
        wait_until(lambda: all(l.released for l in self.supervisor.leases))

    def test_response_size_limit_and_connection_cap(self):
        big = {"padding": "x" * 500}

        def responder(handler, body):
            send_json(handler, 200, big)

        self.add_upstream(responder)
        self.start_gateway(max_response_bytes=100, max_connections=1)
        self.assertEqual(self.server.request_queue_size, 128)
        self.assertEqual(self.server.downstream_timeout, 60.0)
        response = self.request(
            "POST", "/v1/chat/completions",
            body=b'{"model": "model-a"}',
            headers={"Authorization": "Bearer edge-secret",
                     "Content-Type": "application/json"})
        self.assertEqual(response.status, 502)
        self.assertEqual(response.json()["error"]["code"],
                         "upstream_response_too_large")
        wait_until(lambda: self.supervisor.leases[0].released)

        self.assertTrue(self.server._conn_semaphore.acquire(blocking=False))
        try:
            busy = self.request("GET", "/health")
            self.assertEqual(busy.status, 503)
        finally:
            self.server._conn_semaphore.release()
        recovered = self.request("GET", "/health")
        self.assertEqual(recovered.status, 200)

    def test_slow_drip_refusal_does_not_block_accept_loop(self):
        self.start_gateway(max_connections=1)
        self.assertTrue(self.server._conn_semaphore.acquire(blocking=False))
        released = False
        stop_drip = threading.Event()
        slow = None
        sender = None
        try:
            slow = socket.create_connection(("127.0.0.1", self.port),
                                            timeout=2.0)

            def drip():
                while not stop_drip.is_set():
                    try:
                        slow.sendall(b"X")
                    except OSError:
                        return
                    stop_drip.wait(0.02)

            sender = threading.Thread(target=drip, daemon=True)
            sender.start()
            readable, _, _ = select.select([slow], [], [], 2.0)
            self.assertTrue(readable,
                            "server did not refuse the over-capacity socket")
            self.server._conn_semaphore.release()
            released = True
            started = time.monotonic()
            response = self.request("GET", "/health", timeout=2.0)
            elapsed = time.monotonic() - started
            self.assertEqual(response.status, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "ok")
            self.assertLess(elapsed, 1.0,
                            "slow-drip refusal blocked the accept loop")
        finally:
            stop_drip.set()
            if sender is not None:
                sender.join(1.0)
            if slow is not None:
                slow.close()
            if not released:
                self.server._conn_semaphore.release()


class ValidationAndErrorTest(GatewayTestBase):
    def test_missing_wrong_type_and_unknown_model_zero_allocation(self):
        self.start_gateway()
        auth = {"Authorization": "Bearer edge-secret",
                "Content-Type": "application/json"}
        cases = [
            (b"{}", 400, "model", None),
            (b'{"model": 123}', 400, "model", None),
            (b'{"model": ""}', 400, "model", None),
            (b'{"model": null}', 400, "model", None),
            (b'{"model": ["a"]}', 400, "model", None),
        ]
        for body, status, param, code in cases:
            with self.subTest(body=body):
                response = self.request("POST", "/v1/chat/completions",
                                        body=body, headers=auth)
                self.assertEqual(response.status, status)
                error = response.json()["error"]
                self.assertEqual(error["param"], param)
                self.assertEqual(error["code"], code)
                self.assertEqual(error["type"], "invalid_request_error")

        unknown = self.request(
            "POST", "/v1/chat/completions", body=b'{"model": "missing"}',
            headers=auth)
        self.assertEqual(unknown.status, 404)
        error = unknown.json()["error"]
        self.assertEqual(error["code"], "model_not_found")
        self.assertEqual(error["param"], "model")

        disabled = self.request(
            "POST", "/v1/chat/completions", body=b'{"model": "model-c"}',
            headers=auth)
        self.assertEqual(disabled.status, 404)
        self.assertEqual(disabled.json()["error"]["code"], "model_not_found")

        bad_json = self.request(
            "POST", "/v1/chat/completions", body=b"{not json",
            headers=auth)
        self.assertEqual(bad_json.status, 400)
        self.assertEqual(bad_json.json()["error"]["code"], "invalid_json")

        not_object = self.request(
            "POST", "/v1/chat/completions", body=b"[]", headers=auth)
        self.assertEqual(not_object.status, 400)

        not_allowed = self.request(
            "POST", "/v1/messages", body=b'{"model": "model-a"}',
            headers=auth)
        self.assertEqual(not_allowed.status, 404)
        self.assertEqual(not_allowed.json()["error"]["code"], "not_found")
        self.assertNotIn("/v1/messages", ALLOWED_POST_PATHS)

        self.assertEqual(self.supervisor.acquire_calls, [])
        self.assertEqual(self.supervisor.leases, [])

    def test_queue_and_load_errors_map_to_envelopes(self):
        self.start_gateway()
        auth = {"Authorization": "Bearer edge-secret",
                "Content-Type": "application/json"}
        cases = [
            (QueueFullError("queue is full"), 429, "queue_full",
             "rate_limit_error", "1"),
            (QueueTimeoutError("waited too long"), 429, "queue_timeout",
             "rate_limit_error", "1"),
            (ModelLoadError("model failed to load"), 503,
             "model_load_failed", "server_error", "5"),
            (ShuttingDownError("going down"), 503, "shutting_down",
             "server_error", "1"),
        ]
        for error, status, code, error_type, retry_after in cases:
            with self.subTest(code=code):
                self.supervisor.acquire_error = error
                response = self.request(
                    "POST", "/v1/chat/completions",
                    body=b'{"model": "model-a"}', headers=auth)
                self.assertEqual(response.status, status)
                body = response.json()
                self.assertEqual(body["error"]["code"], code)
                self.assertEqual(body["error"]["type"], error_type)
                self.assertEqual(response.header("Retry-After"), retry_after)
                self.assertEqual(response.header("Content-Type"),
                                 "application/json")
        self.supervisor.acquire_error = None
        self.assertEqual(self.supervisor.leases, [])

    def test_acquire_cancelled_sends_no_spurious_response(self):
        self.start_gateway()
        self.supervisor.acquire_error = AcquireCancelledError("cancelled")
        sock = raw_post(self.port, "/v1/chat/completions",
                        b'{"model": "model-a"}',
                        {"Authorization": "Bearer edge-secret",
                         "Content-Type": "application/json"})
        sock.settimeout(3.0)
        data = b""
        try:
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        finally:
            sock.close()
        self.assertEqual(data, b"")

    def test_disconnect_while_acquiring_sets_cancel_event(self):
        self.start_gateway()
        seen_cancel = threading.Event()

        def wait_for_cancel(model_id, cancel_event):
            if cancel_event is not None and cancel_event.wait(3.0):
                seen_cancel.set()
                return AcquireCancelledError("client went away")
            return QueueTimeoutError("never cancelled")

        self.supervisor.acquire_error = wait_for_cancel
        sock = raw_post(self.port, "/v1/chat/completions",
                        b'{"model": "model-a"}',
                        {"Authorization": "Bearer edge-secret",
                         "Content-Type": "application/json"})
        time.sleep(0.05)
        sock.close()
        self.assertTrue(seen_cancel.wait(2.0),
                        "disconnect did not set acquire cancel event")
        self.assertEqual(self.supervisor.leases, [])


class ProxyTest(GatewayTestBase):
    def test_nonstream_proxy_preserves_body_status_headers_and_auth(self):
        seen = {}

        def responder(handler, body):
            seen["lease_released"] = (
                not self.supervisor.leases
                or self.supervisor.leases[0].released)
            send_json(handler, 200, {"id": "cmpl-1", "choices": []},
                      headers={"Retry-After": "3", "X-Upstream": "yes"})

        upstream = self.add_upstream(responder, api_key="child-key-a")
        self.start_gateway()
        raw = (b'{ "model": "model-a", "messages": '
               b'[{"role": "user", "content": "hi"}], "temperature": 0.5 }')
        response = self.request(
            "POST", "/v1/chat/completions", body=raw,
            headers={
                "Authorization": "Bearer edge-secret",
                "x-api-key": "client-x-key",
                "Content-Type": "application/json",
                "X-Custom": "abc",
                "Keep-Alive": "timeout=5",
                "Connection": "keep-alive",
            })
        self.assertEqual(response.status, 200)
        self.assertEqual(response.body, b'{"id":"cmpl-1","choices":[]}')
        self.assertEqual(response.header("Retry-After"), "3")
        self.assertEqual(response.header("X-Upstream"), "yes")
        self.assertEqual(response.header("Connection"), "close")
        self.assertFalse(seen["lease_released"])

        self.assertEqual(len(self.supervisor.leases), 1)
        lease = self.supervisor.leases[0]
        wait_until(lambda: lease.released)
        self.assertEqual(lease.release_calls, 1)
        cancel = self.supervisor.acquire_calls[0][1]
        self.assertIsNotNone(cancel)
        self.assertFalse(cancel.is_set())

        self.assertEqual(len(upstream.requests), 1)
        recorded = upstream.requests[0]
        self.assertEqual(recorded["path"], "/v1/chat/completions")
        self.assertEqual(recorded["body"], raw)
        hdrs = recorded["headers"]
        self.assertEqual(hdrs["authorization"], "Bearer child-key-a")
        self.assertNotIn("edge-secret", json.dumps(hdrs))
        self.assertNotIn("x-api-key", hdrs)
        self.assertEqual(hdrs["connection"], "close")
        self.assertEqual(hdrs["x-custom"], "abc")
        self.assertTrue(hdrs["host"].startswith("127.0.0.1:"))
        self.assertNotIn("keep-alive", hdrs)
        self.assertEqual(hdrs["content-type"], "application/json")

    def test_completions_child_error_envelope_and_retry_after_preserved(self):
        error_body = json.dumps({
            "error": {
                "message": "child rate limited",
                "type": "rate_limit_error",
                "param": None,
                "code": "queue_full",
            },
        }, separators=(",", ":")).encode("utf-8")

        def responder(handler, body):
            handler.send_response(429)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(error_body)))
            handler.send_header("Retry-After", "7")
            handler.send_header("X-Request-Id", "req_child")
            handler.end_headers()
            handler.wfile.write(error_body)

        upstream = self.add_upstream(responder)
        self.start_gateway()
        response = self.request(
            "POST", "/v1/completions", body=b'{"model": "model-a", "prompt": "x"}',
            headers={"Authorization": "Bearer edge-secret",
                     "Content-Type": "application/json"})
        self.assertEqual(response.status, 429)
        self.assertEqual(response.body, error_body)
        self.assertEqual(response.header("Retry-After"), "7")
        self.assertEqual(response.header("X-Request-Id"), "req_child")
        self.assertEqual(response.header("Content-Type"), "application/json")
        wait_until(lambda: self.supervisor.leases[0].released)
        self.assertEqual(upstream.requests[0]["path"], "/v1/completions")

    def test_sse_streams_chunk_by_chunk_and_holds_lease(self):
        gate = threading.Event()
        first_sent = threading.Event()
        self.addCleanup(gate.set)

        def responder(handler, body):
            handler.close_connection = True
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("X-Stream", "yes")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"data: one\n\n")
            handler.wfile.flush()
            first_sent.set()
            gate.wait(5.0)
            try:
                handler.wfile.write(b"data: two\n\n")
                handler.wfile.flush()
            except OSError:
                pass

        self.add_upstream(responder)
        self.start_gateway()
        body = b'{"model": "model-a", "stream": true}'
        sock = raw_post(self.port, "/v1/chat/completions", body,
                        {"Authorization": "Bearer edge-secret",
                         "Content-Type": "application/json"})
        self.addCleanup(sock.close)
        self.assertTrue(first_sent.wait(3.0))
        data = recv_until(sock, b"data: one\n\n")
        status, headers, rest = split_headers(data)
        self.assertEqual(status, 200)
        self.assertEqual(header_value(headers, "Content-Type"),
                         "text/event-stream")
        self.assertEqual(header_value(headers, "X-Stream"), "yes")
        self.assertEqual(header_value(headers, "Connection"), "close")
        self.assertIsNone(header_value(headers, "Content-Length"))
        self.assertIsNone(header_value(headers, "Transfer-Encoding"))
        self.assertIn(b"data: one\n\n", rest)

        lease = self.supervisor.leases[0]
        self.assertFalse(lease.released)
        self.assertFalse(self.supervisor.acquire_calls[0][1].is_set())
        gate.set()
        sock.settimeout(3.0)
        tail = rest
        while b"data: two\n\n" not in tail:
            chunk = sock.recv(4096)
            if not chunk:
                break
            tail += chunk
        self.assertIn(b"data: one\n\n", tail)
        self.assertIn(b"data: two\n\n", tail)
        wait_until(lambda: lease.released)
        self.assertEqual(lease.release_calls, 1)
        self.assertFalse(self.supervisor.acquire_calls[0][1].is_set())

    def test_sse_done_terminates_stream_when_child_keeps_connection_open(self):
        hold = threading.Event()
        self.addCleanup(hold.set)

        def responder(handler, body):
            handler.close_connection = True
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"data: one\n\ndata: [DO")
            handler.wfile.flush()
            time.sleep(0.15)
            handler.wfile.write(b"NE]\n\n")
            handler.wfile.flush()
            # Keep the child HTTP connection open after the terminal event.
            hold.wait(5.0)

        self.add_upstream(responder)
        self.start_gateway()
        sock = raw_post(self.port, "/v1/chat/completions",
                        b'{"model": "model-a", "stream": true}',
                        {"Authorization": "Bearer edge-secret",
                         "Content-Type": "application/json"})
        self.addCleanup(sock.close)
        sock.settimeout(3.0)
        data = recv_until(sock, b"data: [DONE]\n\n")
        status, headers, rest = split_headers(data)
        self.assertEqual(status, 200)
        self.assertEqual(header_value(headers, "Content-Type"),
                         "text/event-stream")
        tail = rest
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            tail += chunk
        self.assertEqual(tail, b"data: one\n\ndata: [DONE]\n\n")
        lease = self.supervisor.leases[0]
        wait_until(lambda: lease.released, timeout=2.0,
                   message="terminal [DONE] did not release the lease")
        self.assertEqual(lease.release_calls, 1)

    def test_disconnect_while_waiting_for_response_headers_releases_lease(self):
        request_seen = threading.Event()
        upstream_closed = threading.Event()
        hold = threading.Event()
        self.addCleanup(hold.set)

        def responder(handler, body):
            request_seen.set()
            # Never send response headers: the gateway blocks in getresponse()
            # (the shape of a child queued behind a stalled engine turn).
            try:
                handler.connection.settimeout(5.0)
                if handler.connection.recv(1) == b"":
                    upstream_closed.set()
            except OSError:
                upstream_closed.set()
            hold.wait(5.0)

        self.add_upstream(responder)
        self.start_gateway(upstream_timeout=10.0)
        sock = raw_post(self.port, "/v1/chat/completions",
                        b'{"model": "model-a"}',
                        {"Authorization": "Bearer edge-secret",
                         "Content-Type": "application/json"})
        self.assertTrue(request_seen.wait(3.0))
        lease = self.supervisor.leases[0]
        cancel = self.supervisor.acquire_calls[0][1]
        self.assertFalse(lease.released)
        sock.close()
        wait_until(lambda: cancel.is_set(), timeout=2.0,
                   message="downstream disconnect did not set cancellation")
        wait_until(lambda: lease.released, timeout=2.0,
                   message="waiting for headers did not release the lease")
        self.assertTrue(upstream_closed.wait(2.0),
                        "upstream was not closed after disconnect")
        self.assertEqual(lease.release_calls, 1)

    def test_disconnect_during_blocked_read_closes_upstream_and_releases_lease(self):
        first_sent = threading.Event()
        upstream_closed = threading.Event()
        hold = threading.Event()
        self.addCleanup(hold.set)

        def responder(handler, body):
            handler.close_connection = True
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"data: first\n\n")
            handler.wfile.flush()
            first_sent.set()
            # Block with no further upstream data so the gateway is stuck in
            # read1() until cancellation interrupts it. Keep the child socket
            # open after seeing the gateway close it: a Windows shutdown alone
            # does not wake the blocked read, so the lease must release without
            # waiting for this handler to finish.
            try:
                handler.connection.settimeout(5.0)
                if handler.connection.recv(1) == b"":
                    upstream_closed.set()
            except OSError:
                upstream_closed.set()
            hold.wait(5.0)

        self.add_upstream(responder)
        self.start_gateway(upstream_timeout=10.0)
        sock = raw_post(self.port, "/v1/chat/completions",
                        b'{"model": "model-a", "stream": true}',
                        {"Authorization": "Bearer edge-secret",
                         "Content-Type": "application/json"})
        self.assertTrue(first_sent.wait(3.0))
        data = recv_until(sock, b"data: first\n\n")
        self.assertIn(b"data: first\n\n", data)
        lease = self.supervisor.leases[0]
        cancel = self.supervisor.acquire_calls[0][1]
        self.assertFalse(lease.released)
        sock.close()
        wait_until(lambda: cancel.is_set(), timeout=2.0,
                   message="downstream disconnect did not set cancellation")
        wait_until(lambda: lease.released, timeout=2.0,
                   message="blocked read did not release the lease promptly")
        self.assertTrue(upstream_closed.wait(2.0),
                        "blocked upstream read was not interrupted")
        self.assertEqual(lease.release_calls, 1)

    def test_midstream_disconnect_closes_upstream_and_releases_lease(self):
        first_sent = threading.Event()
        upstream_closed = threading.Event()
        stop = threading.Event()
        self.addCleanup(stop.set)

        def responder(handler, body):
            handler.close_connection = True
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Connection", "close")
            handler.end_headers()
            try:
                handler.wfile.write(b"data: first\n\n")
                handler.wfile.flush()
            except OSError:
                upstream_closed.set()
                return
            first_sent.set()
            index = 0
            while not stop.is_set() and index < 1000:
                try:
                    handler.wfile.write(
                        f"data: tick-{index}\n\n".encode("ascii"))
                    handler.wfile.flush()
                except OSError:
                    upstream_closed.set()
                    return
                index += 1
                time.sleep(0.02)
            upstream_closed.set()

        self.add_upstream(responder)
        self.start_gateway()
        sock = raw_post(self.port, "/v1/chat/completions",
                        b'{"model": "model-a", "stream": true}',
                        {"Authorization": "Bearer edge-secret",
                         "Content-Type": "application/json"})
        self.assertTrue(first_sent.wait(3.0))
        data = recv_until(sock, b"data: first\n\n")
        self.assertIn(b"data: first\n\n", data)
        lease = self.supervisor.leases[0]
        cancel = self.supervisor.acquire_calls[0][1]
        self.assertFalse(lease.released)
        sock.close()
        wait_until(lambda: cancel.is_set(), timeout=3.0,
                   message="downstream disconnect did not set cancellation")
        wait_until(lambda: lease.released, timeout=3.0,
                   message="lease was not released after disconnect")
        self.assertTrue(upstream_closed.wait(3.0),
                        "upstream connection was not closed on disconnect")
        self.assertEqual(lease.release_calls, 1)


class ShutdownTest(GatewayTestBase):
    def test_graceful_shutdown_calls_supervisor_shutdown(self):
        self.start_gateway()
        response = self.request("GET", "/health")
        self.assertEqual(response.status, 200)
        self.assertEqual(self.supervisor.shutdown_calls, 0)
        self.server.shutdown()
        self.assertEqual(self.supervisor.shutdown_calls, 1)
        self.server.server_close()
        self.assertEqual(self.supervisor.shutdown_calls, 1)


FAKE_CHILD_SOURCE = r'''
import argparse
import http.server
import json
import os
import signal
import sys

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True)
p.add_argument("--model-id", default="")
args, _unknown = p.parse_known_args()

def _bye(signum, frame):
    os._exit(0)

for _sig in [signal.SIGTERM] + ([signal.SIGBREAK]
                                if hasattr(signal, "SIGBREAK") else []):
    try:
        signal.signal(_sig, _bye)
    except (OSError, ValueError):
        pass

API_KEY = os.environ.get("COLI_API_KEY", "")

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, payload, extra=None):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/health":
            self._send(404, {"error": {"message": "Not found.",
                                       "type": "invalid_request_error",
                                       "param": None, "code": "not_found"}})
            return
        authed = bool(API_KEY) and (
            self.headers.get("Authorization", "") == "Bearer " + API_KEY)
        payload = {"status": "ok"}
        if authed:
            payload["scheduler"] = {"active": 0, "queued": 0}
            payload["arch"] = "fake"
        self._send(200, payload)

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            self._send(404, {"error": {"message": "Not found.",
                                       "type": "invalid_request_error",
                                       "param": None, "code": "not_found"}})
            return
        if self.headers.get("Authorization", "") != "Bearer " + API_KEY:
            self._send(401, {"error": {"message": "Invalid or missing API key.",
                                       "type": "authentication_error",
                                       "param": None,
                                       "code": "invalid_api_key"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        self._send(200, {
            "id": "fake-child",
            "object": "chat.completion",
            "path": self.path,
            "request_body": body.decode("utf-8", "replace"),
        }, extra={"X-Child": "yes"})

class Server(http.server.ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

server = Server(("127.0.0.1", args.port), Handler)
server.serve_forever(poll_interval=0.05)
'''


class GatewayIntegrationTest(GatewayTestBase):
    def test_real_supervisor_backend_factory_and_gateway(self):
        child_script = os.path.join(self.tmp, "fake_child.py")
        with open(child_script, "w", encoding="utf-8") as handle:
            handle.write(FAKE_CHILD_SOURCE)
        log_dir = os.path.join(self.tmp, "logs")

        def builder(spec, port):
            return [sys.executable, child_script, "--port", str(port),
                    "--model-id", spec.id]

        inner_factory = ServeBackendFactory(
            command_builder=builder, log_dir=log_dir,
            http_timeout=0.15, ready_poll_interval=0.02,
            graceful_timeout=1.5, hard_timeout=2.0)
        created = []

        def factory(spec):
            backend = inner_factory(spec)
            created.append(backend)
            return backend

        registry = make_registry(make_spec("model-a"),
                                 make_spec("model-b"))
        supervisor = ModelSupervisor(
            registry, factory, idle_timeout=60.0, max_queue=4,
            queue_timeout=10.0, load_timeout=10.0, drain_timeout=5.0,
            poll_interval=0.01)
        server = create_gateway_server(
            registry, supervisor, host="127.0.0.1", port=0,
            api_key="edge-secret", upstream_timeout=5.0,
            disconnect_poll_interval=0.02)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            auth = {"Authorization": "Bearer edge-secret",
                    "Content-Type": "application/json"}
            raw = b'{ "model": "model-a", "messages": [{"role":"user","content":"hi"}] }'
            response = self.request(
                "POST", "/v1/chat/completions", body=raw, headers=auth,
                port=port)
            self.assertEqual(response.status, 200, response.body)
            body = response.json()
            self.assertEqual(body["id"], "fake-child")
            self.assertEqual(body["path"], "/v1/chat/completions")
            self.assertEqual(body["request_body"], raw.decode("utf-8"))
            self.assertEqual(response.header("X-Child"), "yes")
            self.assertEqual(len(created), 1)
            self.assertTrue(created[0].is_alive())

            health = self.request("GET", "/health", headers=auth,
                                  port=port).json()
            self.assertEqual(health["resident"], "model-a")
            self.assertEqual(health["state"], "ready")
            self.assertIsNone(health["last_error"])
            public_health = self.request("GET", "/health", port=port).json()
            self.assertEqual(public_health["status"], "ok")
            self.assertEqual(public_health["resident"], "model-a")
            self.assertEqual(public_health["state"], "ready")
            self.assertNotIn("last_error", public_health)

            models = self.request("GET", "/v1/models", headers=auth,
                                  port=port).json()
            self.assertEqual([entry["id"] for entry in models["data"]],
                             ["model-a", "model-b"])
            self.assertEqual(health_payload(supervisor)["resident"], "model-a")

            switched = self.request(
                "POST", "/v1/chat/completions",
                body=b'{"model": "model-b", "messages": []}',
                headers=auth, port=port)
            self.assertEqual(switched.status, 200, switched.body)
            self.assertEqual(switched.json()["request_body"],
                             '{"model": "model-b", "messages": []}')
            self.assertFalse(created[0].is_alive())
            self.assertTrue(created[1].is_alive())
            health = self.request("GET", "/health", headers=auth,
                                  port=port).json()
            self.assertEqual(health["resident"], "model-b")
            self.assertEqual(health["state"], "ready")

            server.shutdown()
            server.server_close()
            thread.join(2.0)
            self.assertFalse(created[1].is_alive())
            self.assertEqual(supervisor.state, "SHUTTING_DOWN")
            self.assertIsNone(supervisor.active_model)
        finally:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
            thread.join(2.0)


if __name__ == "__main__":
    unittest.main()
