"""HTTP edge for the opt-in OpenAI-compatible model manager (S3b).

Stdlib ThreadingHTTPServer front that authenticates callers, lists registry
entries, exposes supervisor health, and proxies the allowlisted OpenAI POST
endpoints to the active model backend under a supervisor lease.

Dependencies are injected: a ModelRegistry-like object, a ModelSupervisor-like
object (acquire/status/shutdown) and a backend provider returning the active
BackendHandle-like object (port/api_key). The real process launcher lives in
model_backend.ServeBackend; S4 wires the pieces together.
"""

import hmac
import http.client
import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

from model_manager import (
    AcquireCancelledError,
    ManagerError,
    ModelLoadError,
    QueueFullError,
    QueueTimeoutError,
    ShuttingDownError,
)


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_ALLOWED_HOST_LOOPBACK = LOOPBACK_HOSTS | {""}
ALLOWED_POST_PATHS = ("/v1/chat/completions", "/v1/completions")
DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://tauri.localhost",
    "tauri://localhost",
)

HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
})
_STRIPPED_REQUEST_HEADERS = HOP_BY_HOP | {
    "host", "content-length", "authorization", "x-api-key", "origin",
}
_STRIPPED_RESPONSE_HEADERS = HOP_BY_HOP | {
    "content-length", "server", "date",
    "access-control-allow-origin", "access-control-allow-methods",
    "access-control-allow-headers", "access-control-expose-headers",
    "access-control-max-age",
}


def cors_origin_list(given):
    """Allowed browser origins from --cors-origin values (openai_server rules)."""
    if given is None:
        return DEFAULT_CORS_ORIGINS
    if isinstance(given, str):
        given = (given,)
    plain = [origin for origin in given if not origin.startswith("+")]
    added = [origin[1:] for origin in given
             if origin.startswith("+") and origin[1:]]
    base = list(DEFAULT_CORS_ORIGINS) if not plain else plain
    return tuple(dict.fromkeys(base + added))

_STATE_ALIASES = {
    "EMPTY": "idle",
    "LOADING": "loading",
    "READY": "ready",
    "DRAINING": "switching",
    "STOPPING": "stopping",
    "UNLOADING": "unloading",
    "SHUTTING_DOWN": "shutting_down",
}


class _BodyError(Exception):
    def __init__(self, status, message, code=None, param=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.param = param


class _DownstreamGone(Exception):
    pass


class _ResponseTooLarge(Exception):
    pass


def _normalize_state(raw):
    if raw is None:
        return None
    text = str(raw)
    return _STATE_ALIASES.get(text.upper(), text.lower())


def model_entry(spec, created):
    """OpenAI /v1/models entry for an immutable ModelSpec."""
    context = int(spec.context)
    return {
        "id": spec.id,
        "object": "model",
        "created": int(created),
        "owned_by": "colibri",
        "context_length": context,
        "max_model_len": context,
        "input_modalities": ["text"],
        "capabilities": ["chat"],
    }


def health_payload(supervisor):
    status = {}
    fn = getattr(supervisor, "status", None)
    if callable(fn):
        try:
            status = fn() or {}
        except Exception:
            status = {}
    elif isinstance(fn, dict):
        status = fn
    if not isinstance(status, dict):
        status = {}
    raw_state = status.get("state", getattr(supervisor, "state", None))
    resident = status.get(
        "resident",
        status.get("active_model", getattr(supervisor, "active_model", None)),
    )
    last_error = status.get("last_error", getattr(supervisor, "last_error", None))
    payload = {
        "status": "ok",
        "resident": resident,
        "state": _normalize_state(raw_state),
        "last_error": last_error,
    }
    if raw_state is not None:
        payload["supervisor_state"] = str(raw_state)
    if "active_leases" in status:
        payload["active_leases"] = status["active_leases"]
    if "queued" in status:
        payload["queued"] = status["queued"]
    return payload


def default_backend_provider(supervisor):
    """Resolve the active BackendHandle for a model after a lease is held.

    Uses a public accessor when the dependency offers one; otherwise integrates
    with ModelSupervisor's current handle (kept under its condition lock) so
    S2's module needs no edit for S3b.
    """
    def provider(model_id):
        for name in ("backend_for", "get_backend", "active_backend"):
            fn = getattr(supervisor, name, None)
            if callable(fn):
                backend = fn(model_id)
                if backend is not None:
                    backend_model = getattr(backend, "model_id", None)
                    if backend_model is None or backend_model == model_id:
                        return backend
                return None
        cond = getattr(supervisor, "_cond", None)
        if cond is not None and hasattr(supervisor, "_backend"):
            try:
                with cond:
                    if getattr(supervisor, "_active_model", None) != model_id:
                        return None
                    backend = getattr(supervisor, "_backend", None)
            except Exception:
                return None
            backend_model = getattr(backend, "model_id", None)
            if backend is not None and (
                    backend_model is None or backend_model == model_id):
                return backend
            return None
        backend = getattr(supervisor, "backend", None)
        if backend is None:
            return None
        backend_model = getattr(backend, "model_id", None)
        if backend_model is not None and backend_model != model_id:
            return None
        return backend
    return provider


class _InterruptibleSocket(socket.socket):
    """Non-blocking socket whose reads/writes wake promptly on cancellation.

    Windows does not interrupt a blocking recv() when another thread calls
    shutdown(), so a stalled child could pin the proxy thread and its lease
    until the upstream timeout. Every operation polls with select() and checks
    the cancellation event, which behaves identically on POSIX and Windows.
    """

    def __init__(self, family, socktype, proto, cancel_event, poll_interval):
        super().__init__(family, socktype, proto)
        self._cancel_event = cancel_event
        self._poll_interval = max(0.005, float(poll_interval or 0.05))
        self._op_timeout = None
        super().settimeout(0.0)

    def settimeout(self, value):
        self._op_timeout = value

    def gettimeout(self):
        return self._op_timeout

    def setblocking(self, flag):
        self._op_timeout = None if flag else 0.0

    def connect(self, address):
        if self._cancel_event.is_set():
            raise ConnectionAbortedError("request cancelled")
        op_timeout = self._op_timeout
        super().settimeout(op_timeout)
        try:
            super().connect(address)
        finally:
            super().settimeout(0.0)

    def _deadline(self):
        if self._op_timeout is None:
            return None
        return time.monotonic() + float(self._op_timeout)

    def _wait(self, writable, deadline):
        while True:
            if self._cancel_event.is_set():
                return False
            if deadline is None:
                wait = self._poll_interval
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise socket.timeout("timed out")
                wait = min(self._poll_interval, remaining)
            try:
                if writable:
                    _, ready, _ = select.select([], [self], [], wait)
                else:
                    ready, _, _ = select.select([self], [], [], wait)
            except (OSError, ValueError):
                if self._cancel_event.is_set():
                    return False
                raise
            if ready:
                return True

    def recv_into(self, buffer, nbytes=0, flags=0):
        if self._cancel_event.is_set():
            return 0
        deadline = self._deadline()
        while True:
            if self._cancel_event.is_set():
                return 0
            try:
                return super().recv_into(buffer, nbytes, flags)
            except (BlockingIOError, InterruptedError):
                pass
            if not self._wait(False, deadline):
                return 0

    def send(self, data, flags=0):
        if self._cancel_event.is_set():
            raise ConnectionAbortedError("request cancelled")
        deadline = self._deadline()
        while True:
            if self._cancel_event.is_set():
                raise ConnectionAbortedError("request cancelled")
            try:
                return super().send(data, flags)
            except (BlockingIOError, InterruptedError):
                pass
            if not self._wait(True, deadline):
                raise ConnectionAbortedError("request cancelled")

    def sendall(self, data, flags=0):
        view = memoryview(data)
        if view.ndim != 1 or view.itemsize != 1:
            view = memoryview(view.tobytes())
        sent = 0
        total = len(view)
        while sent < total:
            count = self.send(view[sent:], flags)
            if count <= 0:
                raise ConnectionResetError("upstream send made no progress")
            sent += count


class _InterruptibleHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection over _InterruptibleSocket, cancelled by an Event."""

    def __init__(self, host, port, *, timeout, cancel_event, poll_interval):
        super().__init__(host, port, timeout=timeout)
        self._cancel_event = cancel_event
        self._poll_interval = poll_interval

    def connect(self):
        last_error = None
        addresses = socket.getaddrinfo(
            self.host, self.port, 0, socket.SOCK_STREAM)
        for family, socktype, proto, _canonname, address in addresses:
            sock = _InterruptibleSocket(
                family, socktype, proto, self._cancel_event,
                self._poll_interval)
            try:
                sock.settimeout(self.timeout)
                sock.connect(address)
            except OSError as exc:
                last_error = exc
                try:
                    sock.close()
                except OSError:
                    pass
                if self._cancel_event.is_set():
                    raise
                continue
            self.sock = sock
            return
        if last_error is not None:
            raise last_error
        raise OSError(f"no upstream address for {self.host!r}")


def _is_sse_done_line(line):
    line = line.rstrip(b"\r")
    if not line.startswith(b"data"):
        return False
    rest = line[4:]
    if not rest.startswith(b":"):
        return False
    return rest[1:].strip() == b"[DONE]"


class _DisconnectMonitor(threading.Thread):
    """Watch the downstream socket for EOF and set the cancellation event."""

    def __init__(self, sock, cancel_event, interval=0.05):
        super().__init__(name="gateway-disconnect-monitor", daemon=True)
        self._sock = sock
        self._cancel = cancel_event
        self._interval = max(0.01, float(interval or 0.05))
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set() and not self._cancel.is_set():
            try:
                readable, _, _ = select.select(
                    [self._sock], [], [], self._interval)
            except (OSError, ValueError):
                self._cancel.set()
                return
            if not readable:
                continue
            if self._stop_event.is_set():
                return
            try:
                data = self._sock.recv(1, socket.MSG_PEEK)
            except (BlockingIOError, InterruptedError):
                continue
            except (OSError, ValueError):
                self._cancel.set()
                return
            if data == b"":
                self._cancel.set()
                return
            self._stop_event.wait(self._interval)

    def request_stop(self):
        self._stop_event.set()

    def stop(self):
        self._stop_event.set()
        try:
            self.join(self._interval * 4 + 0.2)
        except Exception:
            pass


class ModelGatewayServer(ThreadingHTTPServer):
    """ThreadingHTTPServer configured with registry, supervisor and options."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128

    def __init__(self, server_address, handler_cls, *, registry, supervisor,
                 api_key=None, backend_provider=None,
                 upstream_host="127.0.0.1", upstream_timeout=300.0,
                 downstream_timeout=60.0, max_body_bytes=16 * 1024 * 1024,
                 max_response_bytes=64 * 1024 * 1024,
                 max_connections=64, allowed_hosts=(), cors_origins=None,
                 disconnect_poll_interval=0.05,
                 retry_after_queue_full="1", retry_after_queue_timeout="1",
                 retry_after_model_load="5", log=None):
        self.registry = registry
        self.supervisor = supervisor
        self.api_key = api_key or None
        if backend_provider is None:
            backend_provider = default_backend_provider(supervisor)
        self.backend_provider = backend_provider
        self.upstream_host = upstream_host
        self.upstream_timeout = float(upstream_timeout)
        self.downstream_timeout = (
            None if downstream_timeout is None else float(downstream_timeout))
        self.max_body_bytes = int(max_body_bytes)
        self.max_response_bytes = int(max_response_bytes)
        self.max_connections = max(1, int(max_connections))
        if isinstance(allowed_hosts, str):
            allowed_hosts = (allowed_hosts,)
        self.allowed_hosts = tuple(
            str(host).strip().lower() for host in (allowed_hosts or ())
            if str(host).strip())
        if cors_origins is None:
            cors_origins = DEFAULT_CORS_ORIGINS
        elif isinstance(cors_origins, str):
            cors_origins = (cors_origins,)
        self.cors_origins = tuple(cors_origins)
        self.disconnect_poll_interval = float(disconnect_poll_interval)
        self.retry_after_queue_full = str(retry_after_queue_full)
        self.retry_after_queue_timeout = str(retry_after_queue_timeout)
        self.retry_after_model_load = str(retry_after_model_load)
        self.log = log
        self.created = int(time.time())
        self._conn_semaphore = threading.BoundedSemaphore(self.max_connections)
        self._supervisor_closed = False
        self._supervisor_lock = threading.Lock()
        super().__init__(server_address, handler_cls)

    def process_request(self, request, client_address):
        if not self._conn_semaphore.acquire(blocking=False):
            # Refuse outside the accept loop so a slow-drip client cannot
            # stall healthy requests waiting to be accepted.
            threading.Thread(
                target=self._refuse_over_capacity, args=(request,),
                name="gateway-refusal", daemon=True).start()
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_semaphore.release()
            raise

    def _refuse_over_capacity(self, request):
        """Send a deterministic HTTP 503; drain briefly so close is not a RST.

        Closing a socket with unread request bytes makes Windows reset the
        connection and the client sees WinError 10053 instead of the 503.
        Half-close the write side, then consume what the client already sent
        under a total wall-time deadline and byte cap before closing.
        """
        try:
            request.sendall(
                b"HTTP/1.1 503 Service Unavailable\r\n"
                b"Connection: close\r\nContent-Length: 0\r\n\r\n")
        except OSError:
            pass
        try:
            request.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        deadline = time.monotonic() + 0.1
        cap = 65536
        drained = 0
        try:
            while drained < cap:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                request.settimeout(min(remaining, 0.05))
                chunk = request.recv(cap - drained)
                if not chunk:
                    break
                drained += len(chunk)
        except OSError:
            pass
        try:
            self.shutdown_request(request)
        except OSError:
            pass

    def finish_request(self, request, client_address):
        try:
            super().finish_request(request, client_address)
        finally:
            self._conn_semaphore.release()

    def get_backend(self, model_id):
        try:
            return self.backend_provider(model_id)
        except Exception:
            return None

    def log_message(self, message):
        if self.log is not None:
            try:
                self.log(message)
            except Exception:
                pass

    def _close_supervisor_once(self):
        with self._supervisor_lock:
            if self._supervisor_closed:
                return
            self._supervisor_closed = True
        try:
            self.supervisor.shutdown()
        except Exception:
            pass

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            self._close_supervisor_once()

    def server_close(self):
        try:
            super().server_close()
        finally:
            self._close_supervisor_once()


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "colibri-model-gateway/1.0"

    def setup(self):
        super().setup()
        timeout = getattr(self.server, "downstream_timeout", None)
        if timeout:
            try:
                self.connection.settimeout(float(timeout))
            except OSError:
                pass

    def log_message(self, fmt, *args):
        logger = getattr(self.server, "log", None)
        if logger is not None:
            try:
                logger(fmt % args)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Auth and response helpers
    # ------------------------------------------------------------------

    def _is_authed(self):
        key = self.server.api_key
        if not key:
            return True
        try:
            expected = f"Bearer {key}".encode("utf-8", "surrogateescape")
            supplied = self.headers.get("Authorization", "").encode(
                "utf-8", "surrogateescape")
            if hmac.compare_digest(supplied, expected):
                return True
            x_key = self.headers.get("x-api-key", "").encode(
                "utf-8", "surrogateescape")
            return hmac.compare_digest(x_key, key.encode(
                "utf-8", "surrogateescape"))
        except Exception:
            return False

    def _require_auth(self):
        if self._is_authed():
            return True
        self._send_error(401, "Invalid or missing API key.",
                         code="invalid_api_key",
                         error_type="authentication_error")
        return False

    def _check_host(self):
        """DNS-rebinding guard equivalent to openai_server._check_host."""
        host = self.headers.get("Host", "")
        if host.startswith("["):
            name = host[1:].split("]", 1)[0]
        elif host.count(":") == 1:
            name = host.rsplit(":", 1)[0]
        else:
            name = host
        name = name.strip().lower()
        allowed = set(_ALLOWED_HOST_LOOPBACK)
        allowed.update(getattr(self.server, "allowed_hosts", ()))
        if "*" in allowed:
            return True
        try:
            allowed.add(str(self.server.server_address[0]).strip("[]").lower())
        except Exception:
            pass
        if name in allowed:
            return True
        self._send_error(
            403,
            f"Host header {name or '(empty)'!r} not allowed. Add it with "
            f"--allowed-host {name or '<host>'} (or '*' to accept any host).",
            code="forbidden")
        return False

    def _check_origin(self):
        """CSRF guard equivalent to openai_server._check_origin."""
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        allowed = tuple(getattr(self.server, "cors_origins", ()))
        if "*" in allowed or origin in allowed:
            return True
        host_header = (self.headers.get("Host") or "").strip().lower()
        try:
            origin_netloc = urlsplit(origin).netloc.lower()
        except Exception:
            origin_netloc = ""
        if origin_netloc and origin_netloc == host_header:
            return True
        self._send_error(
            403,
            f"Origin {origin!r} not allowed. Add it with --cors-origin "
            f"{origin}.",
            code="forbidden")
        return False

    def _send_cors_headers(self):
        origin = self.headers.get("Origin")
        if not origin:
            return
        allowed = getattr(self.server, "cors_origins", ())
        if "*" not in allowed and origin not in allowed:
            return
        self.send_header(
            "Access-Control-Allow-Origin", "*" if "*" in allowed else origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, x-api-key")
        self.send_header(
            "Access-Control-Expose-Headers", "Retry-After, x-request-id")
        if "*" not in allowed:
            self.send_header("Vary", "Origin")

    def _send_json(self, status, payload, extra_headers=None):
        data = json.dumps(payload, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, str(value))
        self._send_cors_headers()
        self.end_headers()
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                OSError, TimeoutError):
            pass

    def _send_error(self, status, message, param=None, code=None,
                    error_type="invalid_request_error", headers=None):
        self._send_json(status, {
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            },
        }, extra_headers=headers)

    # ------------------------------------------------------------------
    # GET
    # ------------------------------------------------------------------

    def do_GET(self):
        if not self._check_host():
            return
        path = urlsplit(self.path).path
        if path == "/health":
            # Residency/state are always visible for local acceptance; error
            # detail can contain child log text so it needs configured auth.
            payload = health_payload(self.server.supervisor)
            if not (self.server.api_key and self._is_authed()):
                payload.pop("last_error", None)
            self._send_json(200, payload)
            return
        if not self._require_auth():
            return
        if path == "/v1/models":
            entries = [model_entry(spec, self.server.created)
                       for spec in self.server.registry.list()]
            self._send_json(200, {"object": "list", "data": entries})
            return
        if path.startswith("/v1/models/"):
            model_id = unquote(path[len("/v1/models/"):])
            spec = self.server.registry.get(model_id) if model_id else None
            if spec is None:
                self._send_error(
                    404, f"The model '{model_id}' does not exist.",
                    param="model", code="model_not_found")
                return
            self._send_json(200, model_entry(spec, self.server.created))
            return
        self._send_error(404, "Not found.", code="not_found")

    def do_OPTIONS(self):
        if not self._check_host():
            return
        self.close_connection = True
        try:
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()
        except OSError:
            pass

    # ------------------------------------------------------------------
    # POST
    # ------------------------------------------------------------------

    def do_POST(self):
        if not self._check_host():
            return
        if not self._check_origin():
            return
        path = urlsplit(self.path).path
        if not self._is_authed():
            self.close_connection = True
            self._send_error(401, "Invalid or missing API key.",
                             code="invalid_api_key",
                             error_type="authentication_error")
            return
        if path not in ALLOWED_POST_PATHS:
            self.close_connection = True
            self._send_error(404, "Not found.", code="not_found")
            return
        try:
            raw_body, parsed = self._read_json_body()
        except _BodyError as exc:
            self._send_error(exc.status, exc.message, param=exc.param,
                             code=exc.code)
            return
        model = parsed.get("model")
        if not isinstance(model, str) or not model:
            self._send_error(
                400,
                "Missing or invalid 'model': expected a non-empty string.",
                param="model")
            return
        spec = self.server.registry.get(model)
        if spec is None:
            self._send_error(
                404, f"The model '{model}' does not exist.",
                param="model", code="model_not_found")
            return
        self._proxy(path, model, raw_body)

    def _read_json_body(self):
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise _BodyError(
                400, "Transfer-Encoding is not supported; send one Content-Length.",
                code="invalid_request")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) > 1:
            self.close_connection = True
            raise _BodyError(400, "Multiple Content-Length headers are not supported.",
                             code="invalid_request")
        raw_length = lengths[0].strip() if lengths else "0"
        try:
            length = int(raw_length)
        except ValueError:
            self.close_connection = True
            raise _BodyError(400, "Invalid Content-Length header.",
                             code="invalid_request")
        if length < 0:
            self.close_connection = True
            raise _BodyError(400, "Invalid Content-Length header.",
                             code="invalid_request")
        if length > self.server.max_body_bytes:
            self.close_connection = True
            raise _BodyError(413, "Request body is too large.",
                             code="request_too_large")
        if length == 0:
            body = b""
        else:
            try:
                body = self.rfile.read(length)
            except (TimeoutError, socket.timeout):
                self.close_connection = True
                raise _BodyError(408, "Request body read timed out.",
                                 code="request_timeout")
            if len(body) != length:
                self.close_connection = True
                raise _BodyError(400, "Incomplete request body.",
                                 code="invalid_request")
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _BodyError(400, "Request body must be valid JSON.",
                             code="invalid_json")
        if not isinstance(parsed, dict):
            raise _BodyError(400, "Request body must be a JSON object.",
                             code="invalid_request")
        return body, parsed

    # ------------------------------------------------------------------
    # Proxying
    # ------------------------------------------------------------------

    def _upstream_headers(self, child_key):
        headers = {}
        for name, value in self.headers.items():
            if name.lower() in _STRIPPED_REQUEST_HEADERS:
                continue
            headers[name] = value
        headers["Connection"] = "close"
        headers["Authorization"] = f"Bearer {child_key}"
        if not any(name.lower() == "content-type" for name in headers):
            headers["Content-Type"] = "application/json"
        return headers

    def _proxy(self, path, model_id, raw_body):
        supervisor = self.server.supervisor
        cancel = threading.Event()
        monitor = _DisconnectMonitor(
            self.connection, cancel, self.server.disconnect_poll_interval)
        monitor.start()
        lease = None
        conn = None
        response = None
        try:
            try:
                lease = supervisor.acquire(model_id, cancel_event=cancel)
            except QueueFullError as exc:
                self._send_error(
                    429, str(exc) or "The model transition queue is full.",
                    code="queue_full", error_type="rate_limit_error",
                    headers={"Retry-After": self.server.retry_after_queue_full})
                return
            except QueueTimeoutError as exc:
                self._send_error(
                    429, str(exc) or "Timed out waiting for the model.",
                    code="queue_timeout", error_type="rate_limit_error",
                    headers={"Retry-After":
                             self.server.retry_after_queue_timeout})
                return
            except ModelLoadError as exc:
                self._send_error(
                    503,
                    f"The model '{model_id}' could not be loaded: {exc}",
                    code="model_load_failed", error_type="server_error",
                    headers={"Retry-After":
                             self.server.retry_after_model_load})
                return
            except ShuttingDownError as exc:
                self._send_error(
                    503, str(exc) or "The gateway is shutting down.",
                    code="shutting_down", error_type="server_error",
                    headers={"Retry-After": "1"})
                return
            except AcquireCancelledError:
                return  # client cancelled/gone: send nothing spurious
            except ManagerError as exc:
                self._send_error(
                    503, str(exc) or "The model is unavailable.",
                    code="model_unavailable", error_type="server_error")
                return

            if cancel.is_set():
                return
            backend = self.server.get_backend(model_id)
            if backend is None:
                self._send_error(
                    503, f"No backend is available for model '{model_id}'.",
                    code="model_unavailable", error_type="server_error",
                    headers={"Retry-After":
                             self.server.retry_after_model_load})
                return
            try:
                port = int(backend.port)
                child_key = backend.api_key
            except Exception:
                self._send_error(
                    503, f"The backend for model '{model_id}' is not ready.",
                    code="model_unavailable", error_type="server_error",
                    headers={"Retry-After":
                             self.server.retry_after_model_load})
                return
            if not child_key:
                self._send_error(
                    503, f"The backend for model '{model_id}' has no API key.",
                    code="model_unavailable", error_type="server_error",
                    headers={"Retry-After":
                             self.server.retry_after_model_load})
                return

            conn = _InterruptibleHTTPConnection(
                self.server.upstream_host, port,
                timeout=self.server.upstream_timeout,
                cancel_event=cancel,
                poll_interval=self.server.disconnect_poll_interval)
            headers = self._upstream_headers(child_key)
            try:
                conn.request("POST", path, body=raw_body, headers=headers)
                response = conn.getresponse()
            except (TimeoutError, socket.timeout):
                if cancel.is_set():
                    return
                self._send_error(
                    504, "The model backend timed out.",
                    code="upstream_timeout", error_type="server_error")
                return
            except (OSError, http.client.HTTPException) as exc:
                if cancel.is_set():
                    return
                self._send_error(
                    502, f"The model backend is unavailable: {exc}",
                    code="upstream_unavailable", error_type="server_error")
                return
            if cancel.is_set():
                return
            self._relay_response(response, cancel, monitor)
        except _DownstreamGone:
            cancel.set()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                TimeoutError, socket.timeout):
            cancel.set()
        finally:
            # Every proxied request ends its downstream connection, including
            # silent cancellation paths where no response was sent.
            self.close_connection = True
            # Closing the upstream socket is what lets the child notice a
            # departed client and drain/cancel its engine turn.
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            monitor.stop()
            if lease is not None:
                try:
                    lease.release()
                except Exception:
                    pass

    def _relay_response(self, response, cancel, monitor=None):
        status = response.status
        upstream_headers = response.getheaders()
        content_type = response.getheader("Content-Type") or ""
        is_sse = (content_type.split(";")[0].strip().lower()
                  == "text/event-stream")
        if is_sse:
            self._relay_sse(response, status, upstream_headers, cancel)
            if monitor is not None:
                monitor.request_stop()
            return
        try:
            body = self._read_bounded_response(response)
        except _ResponseTooLarge:
            if monitor is not None:
                monitor.request_stop()
            if not cancel.is_set():
                self._send_error(
                    502, "The model backend response exceeded the size limit.",
                    code="upstream_response_too_large",
                    error_type="server_error")
            return
        except (TimeoutError, socket.timeout):
            if monitor is not None:
                monitor.request_stop()
            if not cancel.is_set():
                self._send_error(
                    504, "The model backend timed out.",
                    code="upstream_timeout", error_type="server_error")
            return
        except (OSError, http.client.HTTPException):
            if monitor is not None:
                monitor.request_stop()
            if not cancel.is_set():
                self._send_error(
                    502, "The model backend response failed.",
                    code="upstream_unavailable", error_type="server_error")
            return
        if monitor is not None:
            monitor.request_stop()
        if cancel.is_set():
            return
        self._send_bytes_response(status, upstream_headers, body, cancel)

    def _read_bounded_response(self, response):
        limit = self.server.max_response_bytes
        chunks = []
        total = 0
        while True:
            if hasattr(response, "read1"):
                chunk = response.read1(65536)
            else:
                chunk = response.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if limit > 0 and total > limit:
                raise _ResponseTooLarge()
            chunks.append(chunk)
        return b"".join(chunks)

    def _send_bytes_response(self, status, upstream_headers, body, cancel):
        self.close_connection = True
        try:
            self.send_response(status)
            for name, value in upstream_headers:
                if name.lower() in _STRIPPED_RESPONSE_HEADERS:
                    continue
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                TimeoutError, socket.timeout, OSError):
            cancel.set()
            raise _DownstreamGone()

    def _relay_sse(self, response, status, upstream_headers, cancel):
        self.close_connection = True
        try:
            self.send_response(status)
            for name, value in upstream_headers:
                if name.lower() in _STRIPPED_RESPONSE_HEADERS:
                    continue
                self.send_header(name, value)
            self.send_header("Connection", "close")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                TimeoutError, socket.timeout, OSError):
            cancel.set()
            raise _DownstreamGone()

        # Track complete SSE lines only for terminal-event detection; relayed
        # bytes are always written verbatim so chunk boundaries cannot corrupt.
        pending = b""
        while True:
            if cancel.is_set():
                return
            try:
                chunk = response.read1(65536)
            except (TimeoutError, socket.timeout):
                cancel.set()
                return
            except (OSError, http.client.HTTPException, ValueError):
                # Upstream broke mid-stream after headers were committed; close
                # the downstream stream without appending a JSON error.
                return
            if not chunk:
                return
            if cancel.is_set():
                return
            terminal = False
            pending += chunk
            while True:
                index = pending.find(b"\n")
                if index < 0:
                    break
                line, pending = pending[:index], pending[index + 1:]
                if _is_sse_done_line(line):
                    terminal = True
                    break
            if terminal:
                pending = b""
            elif len(pending) > 65536:
                # A single line this long cannot be the terminal marker.
                pending = b""
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                    TimeoutError, socket.timeout, OSError):
                cancel.set()
                raise _DownstreamGone()
            if terminal:
                # `data: [DONE]` ends the stream even if the child keeps its
                # HTTP connection open; return so the lease and socket close.
                return


def create_gateway_server(registry, supervisor, *, host="127.0.0.1", port=0,
                          api_key=None, backend_provider=None,
                          upstream_host="127.0.0.1", upstream_timeout=300.0,
                          downstream_timeout=60.0,
                          max_body_bytes=16 * 1024 * 1024,
                          max_response_bytes=64 * 1024 * 1024,
                          max_connections=64, allowed_hosts=(),
                          cors_origins=None,
                          disconnect_poll_interval=0.05,
                          retry_after_queue_full="1",
                          retry_after_queue_timeout="1",
                          retry_after_model_load="5", log=None):
    """Build a bound gateway server; call serve_forever() to run it."""
    if registry is None:
        raise ValueError("registry is required")
    if supervisor is None:
        raise ValueError("supervisor is required")
    api_key = api_key or None
    if host not in LOOPBACK_HOSTS and not api_key:
        raise ValueError(
            f"refusing to bind {host!r} beyond localhost without an API key")
    if not isinstance(port, int) or isinstance(port, bool) \
            or not 0 <= port <= 65535:
        raise ValueError("port must be an integer between 0 and 65535")
    if upstream_host not in ("127.0.0.1", "localhost"):
        raise ValueError("upstream_host must be loopback")
    if max_connections < 1:
        raise ValueError("max_connections must be at least 1")
    if max_body_bytes < 1:
        raise ValueError("max_body_bytes must be at least 1")
    if max_response_bytes < 0:
        raise ValueError("max_response_bytes must not be negative")
    server_cls = ModelGatewayServer
    if ":" in host:
        server_cls = type(
            "ModelGatewayServerIPv6", (ModelGatewayServer,),
            {"address_family": socket.AF_INET6})
    return server_cls(
        (host, port), GatewayHandler,
        registry=registry,
        supervisor=supervisor,
        api_key=api_key,
        backend_provider=backend_provider,
        upstream_host=upstream_host,
        upstream_timeout=upstream_timeout,
        downstream_timeout=downstream_timeout,
        max_body_bytes=max_body_bytes,
        max_response_bytes=max_response_bytes,
        max_connections=max_connections,
        allowed_hosts=allowed_hosts,
        cors_origins=cors_origins,
        disconnect_poll_interval=disconnect_poll_interval,
        retry_after_queue_full=retry_after_queue_full,
        retry_after_queue_timeout=retry_after_queue_timeout,
        retry_after_model_load=retry_after_model_load,
        log=log,
    )
