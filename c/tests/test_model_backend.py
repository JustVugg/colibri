"""CPU-only tests for the real backend process launcher (model_backend.py).

Uses tiny stdlib fake HTTP child processes on loopback, temporary log files,
and mocked platform operations for Windows/POSIX process semantics. No real
models, weights, GPU, or external network are used.
"""

import ctypes
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import model_backend
from model_backend import (
    LIFELINE_ENV,
    LifelineWatcher,
    ServeBackend,
    ServeBackendFactory,
    allocate_loopback_port,
    default_argv,
)
from model_manager import (
    BackendLoadError,
    ModelSupervisor,
    READY,
)
from model_manager import BackendCloseError
from model_registry import ModelRegistry, ModelSpec


FAKE_CHILD_SOURCE = r'''
import argparse
import http.server
import json
import os
import signal
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True)
p.add_argument("--model-id", default="")
p.add_argument("--record", default=None)
p.add_argument("--busy-file", default=None)
p.add_argument("--start-delay", type=float, default=0.0)
p.add_argument("--exit-code", type=int, default=None)
p.add_argument("--log-bytes", type=int, default=0)
p.add_argument("--stderr-bytes", type=int, default=0)
p.add_argument("--no-bind", action="store_true")
p.add_argument("--ignore-signals", action="store_true")
p.add_argument("--spawn-grandchild", default=None)
args, _unknown = p.parse_known_args()

if args.record:
    with open(args.record, "w", encoding="utf-8") as f:
        json.dump({"argv": sys.argv, "env": dict(os.environ)}, f)

SIGNALS = [signal.SIGTERM]
if hasattr(signal, "SIGBREAK"):
    SIGNALS.append(signal.SIGBREAK)
if hasattr(signal, "SIGINT"):
    SIGNALS.append(signal.SIGINT)

if args.ignore_signals:
    for sig in SIGNALS:
        try:
            signal.signal(sig, signal.SIG_IGN)
        except (OSError, ValueError):
            pass
else:
    def _bye(signum, frame):
        if args.busy_file:
            try:
                with open(args.busy_file + ".signal", "w", encoding="utf-8") as f:
                    f.write(str(signum))
            except OSError:
                pass
        os._exit(0)
    for sig in SIGNALS:
        try:
            signal.signal(sig, _bye)
        except (OSError, ValueError):
            pass

if args.log_bytes:
    chunk = ("logline " + "x" * 100 + "\n")
    remaining = args.log_bytes
    while remaining > 0:
        line = chunk[:min(len(chunk), remaining)]
        sys.stdout.write(line)
        sys.stdout.flush()
        remaining -= len(line)
if args.stderr_bytes:
    chunk = ("errline " + "y" * 100 + "\n")
    remaining = args.stderr_bytes
    while remaining > 0:
        line = chunk[:min(len(chunk), remaining)]
        sys.stderr.write(line)
        sys.stderr.flush()
        remaining -= len(line)

if args.spawn_grandchild:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"])
    with open(args.spawn_grandchild, "w", encoding="utf-8") as f:
        f.write(str(child.pid))

if args.start_delay > 0:
    deadline = time.monotonic() + args.start_delay
    while time.monotonic() < deadline:
        time.sleep(0.02)

if args.exit_code is not None:
    print("fatal boom", flush=True)
    sys.exit(args.exit_code)

if args.no_bind:
    while True:
        time.sleep(0.02)

api_key = os.environ.get("COLI_API_KEY", "")


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        authed = bool(api_key) and (
            self.headers.get("Authorization", "") == "Bearer " + api_key)
        state = {}
        if args.busy_file:
            try:
                with open(args.busy_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
            except (OSError, ValueError):
                state = {}
        status = int(state.get("http_status", 200))
        if state.get("invalid_json"):
            body = b"not-json"
        else:
            payload = {"status": state.get("status", "ok")}
            if authed and state.get("include_scheduler", True):
                payload["scheduler"] = {
                    "active": state.get("active", 0),
                    "queued": state.get("queued", 0),
                }
                payload["arch"] = "fake"
            if "engine_loaded" in state:
                payload["engine_loaded"] = state["engine_loaded"]
            body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server(http.server.ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True


try:
    server = Server(("127.0.0.1", args.port), Handler)
except OSError as exc:
    print("Address already in use: %s" % exc, flush=True)
    sys.exit(3)
server.serve_forever(poll_interval=0.05)
'''


def make_spec(model_id="model-a", **overrides):
    values = dict(
        id=model_id,
        path=f"/fake/models/{model_id}",
        enabled=True,
        context=8192,
        max_context=262144,
        family_id="qwen36",
    )
    values.update(overrides)
    return ModelSpec(**values)


def wait_until(predicate, timeout=3.0, message="condition not reached"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message)


def http_get(port, path="/health", key=None, timeout=1.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Accept": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        body = response.read(65536)
        return response.status, json.loads(body.decode("utf-8"))
    finally:
        conn.close()


def pid_alive(pid):
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return False


class FakeProc:
    def __init__(self, pid=4242, alive=True):
        self.pid = pid
        self.alive = alive
        self.returncode = None

    def poll(self):
        if self.alive:
            return None
        return self.returncode if self.returncode is not None else 0

    def wait(self, timeout=None):
        if self.alive:
            raise subprocess.TimeoutExpired(self.pid, timeout or 0)
        return self.poll()

    def kill(self):
        self.alive = False
        self.returncode = -9


class FakePopen:
    def __init__(self, proc):
        self.proc = proc
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        return self.proc


class FakePosixOps:
    name = "posix"

    def __init__(self):
        self.events = []
        self.deliver = True
        self.graceful_exits = True
        self.hard_exits = True
        self.descendants = 0

    def uses_lifeline(self):
        return True

    def spawn_kwargs(self, lifeline_fd=None):
        kwargs = {"start_new_session": True}
        if lifeline_fd is not None:
            kwargs["pass_fds"] = (lifeline_fd,)
        return kwargs

    def after_spawn(self, proc, pid):
        self.events.append(("after_spawn", pid))
        return None

    def graceful_signal(self, proc, pid, pgid):
        self.events.append(("graceful", pid, pgid))
        if not self.deliver:
            return False
        if self.graceful_exits:
            proc.alive = False
            proc.returncode = 0
        return True

    def hard_kill(self, proc, pid, pgid, job):
        self.events.append(("hard", pid, pgid))
        if self.hard_exits:
            proc.alive = False
            proc.returncode = -9

    def descendants_alive(self, pid, pgid, job):
        return self.descendants > 0

    def release_job(self, job):
        self.events.append(("release_job", job))


class FakeWindowsOps:
    name = "win32"

    def __init__(self):
        self.events = []
        self.deliver = True
        self.graceful_exits = True
        self.hard_exits = True
        self.descendants = 0
        self.job_value = "FAKE-JOB"
        self.job_error = None

    def uses_lifeline(self):
        return False

    def spawn_kwargs(self, lifeline_fd=None):
        return {"creationflags": 0x00000200}

    def after_spawn(self, proc, pid):
        self.events.append(("job", pid))
        if self.job_error is not None:
            raise self.job_error
        return self.job_value

    def graceful_signal(self, proc, pid, pgid):
        self.events.append(("ctrl_break", pid))
        if not self.deliver:
            return False
        if self.graceful_exits:
            proc.alive = False
            proc.returncode = 0
        return True

    def hard_kill(self, proc, pid, pgid, job):
        self.events.append(("terminate_job" if job else "proc_kill", job))
        if self.hard_exits:
            proc.alive = False
            proc.returncode = 1

    def descendants_alive(self, pid, pgid, job):
        return self.descendants > 0

    def release_job(self, job):
        self.events.append(("release_job", job))


class ServeBackendTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="model_backend_test_")
        self.log_dir = os.path.join(self.tmp, "logs")
        os.makedirs(self.log_dir)
        self.child_script = os.path.join(self.tmp, "fake_child.py")
        with open(self.child_script, "w", encoding="utf-8") as handle:
            handle.write(FAKE_CHILD_SOURCE)
        self.backends = []

    def tearDown(self):
        for backend in self.backends:
            try:
                backend.close()
            except Exception:
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_backend(self, spec=None, **options):
        spec = spec or make_spec("model-a")
        defaults = dict(
            log_dir=self.log_dir,
            http_timeout=0.15,
            ready_poll_interval=0.02,
            graceful_timeout=1.5,
            hard_timeout=2.0,
        )
        defaults.update(options)
        backend = ServeBackend(spec, **defaults)
        self.backends.append(backend)
        return backend

    def make_builder(self, **options):
        options = dict(options)

        def build(spec, port):
            argv = [
                sys.executable, self.child_script,
                "--port", str(port),
                "--model-id", spec.id,
            ]
            for key, value in options.items():
                flag = "--" + key.replace("_", "-")
                if isinstance(value, bool):
                    if value:
                        argv.append(flag)
                elif callable(value):
                    resolved = value(spec, port)
                    if resolved is not None:
                        argv.extend([flag, str(resolved)])
                elif value is not None:
                    argv.extend([flag, str(value)])
            return argv

        return build


class DefaultCommandAndEnvTest(ServeBackendTestBase):
    def test_default_argv_exact(self):
        spec = make_spec("model-a", path="/models/a", context=16384,
                         args=("--ram", "8"))
        argv = default_argv(spec, 43210, python="/py", coli_path="/c/coli")
        self.assertEqual(argv, [
            "/py", "/c/coli", "serve",
            "--model", "/models/a",
            "--host", "127.0.0.1",
            "--port", "43210",
            "--model-id", "model-a",
            "--ctx", "16384",
            "--ram", "8",
        ])

    def test_argv_env_invariants_and_random_key(self):
        record = os.path.join(self.tmp, "record.json")
        spec = make_spec(
            "model-a",
            env={
                "COLI_IDLE_TIMEOUT": "999",
                "COLI_API_KEY": "spec-key-must-lose",
                "COLI_ENGINE_NO_WINDOW": "0",
                "FOO": "bar",
            },
        )
        backend = self.make_backend(
            spec=spec,
            command_builder=self.make_builder(record=record))
        backend.start()
        self.assertNotIn("--api-key", backend.command)
        self.assertNotIn("--api-key=", " ".join(backend.command))
        self.assertEqual(backend.env["COLI_IDLE_TIMEOUT"], "0")
        self.assertEqual(backend.env["COLI_API_KEY"], backend.api_key)
        self.assertNotEqual(backend.api_key, "spec-key-must-lose")
        self.assertEqual(backend.env["FOO"], "bar")
        if sys.platform == "win32":
            self.assertEqual(backend.env["COLI_ENGINE_NO_WINDOW"], "1")
        else:
            self.assertNotIn(LIFELINE_ENV, backend.env)

        backend.wait_ready(3.0, lambda: False)
        with open(record, "r", encoding="utf-8") as handle:
            recorded = json.load(handle)
        self.assertEqual(recorded["env"]["COLI_IDLE_TIMEOUT"], "0")
        self.assertEqual(recorded["env"]["COLI_API_KEY"], backend.api_key)
        self.assertEqual(recorded["env"]["FOO"], "bar")
        if sys.platform == "win32":
            self.assertEqual(recorded["env"]["COLI_ENGINE_NO_WINDOW"], "1")
        self.assertNotIn(backend.api_key, recorded["argv"])
        backend.close()


class MockedPlatformTest(ServeBackendTestBase):
    def test_posix_argv_env_lifeline_and_graceful_close(self):
        proc = FakeProc(pid=5150)
        popen = FakePopen(proc)
        ops = FakePosixOps()
        spec = make_spec(
            "model-a", path="/models/a", context=4096, args=("--ram", "2"))
        backend = self.make_backend(
            spec=spec, platform_name="linux", ops=ops, popen=popen,
            base_env={"EXISTING": "1", "PYTHONPATH": "/old/path"},
            python="/py", coli_path="/c/coli", cwd="/c",
            graceful_timeout=0.5, hard_timeout=0.5,
            port_allocator=lambda host: 43111)
        backend.start()
        self.assertEqual(len(popen.calls), 1)
        argv, kwargs = popen.calls[0]
        self.assertEqual(argv, default_argv(
            spec, 43111, python="/py", coli_path="/c/coli"))
        self.assertEqual(kwargs["cwd"], "/c")
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertTrue(kwargs["start_new_session"])
        self.assertIn("pass_fds", kwargs)
        self.assertEqual(len(kwargs["pass_fds"]), 1)
        env = kwargs["env"]
        self.assertEqual(env["COLI_IDLE_TIMEOUT"], "0")
        self.assertEqual(env["COLI_API_KEY"], backend.api_key)
        self.assertEqual(env["EXISTING"], "1")
        self.assertEqual(env[LIFELINE_ENV], str(kwargs["pass_fds"][0]))
        parts = env["PYTHONPATH"].split(os.pathsep)
        sitecustomize = os.path.join(parts[0], "sitecustomize.py")
        self.assertTrue(os.path.isfile(sitecustomize))
        with open(sitecustomize, "r", encoding="utf-8") as handle:
            self.assertIn("install_lifeline_watcher", handle.read())
        self.assertIn("/old/path", parts)
        self.assertEqual(backend.env["COLI_IDLE_TIMEOUT"], "0")

        backend.close()
        self.assertEqual(ops.events[0], ("after_spawn", 5150))
        self.assertIn(("graceful", 5150, 5150), ops.events)
        self.assertNotIn(("hard", 5150, 5150), ops.events)
        self.assertFalse(backend.is_alive())
        self.assertIsNone(backend._lifeline_write_fd)
        self.assertFalse(os.path.exists(parts[0]))

    def test_posix_hard_ladder_on_ignored_graceful(self):
        proc = FakeProc(pid=5151)
        ops = FakePosixOps()
        ops.graceful_exits = False
        ops.hard_exits = True
        backend = self.make_backend(
            platform_name="linux", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.1,
            hard_timeout=0.5)
        backend.start()
        backend.close()
        self.assertIn(("hard", 5151, 5151), ops.events)
        self.assertLess(ops.events.index(("graceful", 5151, 5151)),
                        ops.events.index(("hard", 5151, 5151)))
        self.assertFalse(proc.alive)
        self.assertFalse(backend.is_alive())

    def test_posix_unreaped_child_raises_and_retry_succeeds(self):
        proc = FakeProc(pid=5152)
        ops = FakePosixOps()
        ops.graceful_exits = False
        ops.hard_exits = False
        backend = self.make_backend(
            platform_name="linux", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.1,
            hard_timeout=0.1)
        backend.start()
        with self.assertRaises(BackendCloseError):
            backend.close()
        self.assertTrue(backend.is_alive())
        ops.hard_exits = True
        backend.close()
        self.assertFalse(proc.alive)
        self.assertFalse(backend.is_alive())

    def test_main_exited_distinguishes_main_process_from_descendants(self):
        proc = FakeProc(pid=5155)
        ops = FakePosixOps()
        backend = self.make_backend(
            platform_name="linux", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.1,
            hard_timeout=0.1)
        backend.start()
        self.assertFalse(backend.main_exited())
        proc.alive = False  # main exited, process group still has a descendant
        ops.descendants = 1
        self.assertTrue(backend.main_exited())
        self.assertTrue(backend.is_alive(),
                        "is_alive remains the close-time reaping proof")
        ops.descendants = 0
        backend.close()
        self.assertTrue(backend.main_exited())
        self.assertFalse(backend.is_alive())

    def test_posix_lingering_group_member_is_hard_killed(self):
        proc = FakeProc(pid=5153)
        ops = FakePosixOps()
        backend = self.make_backend(
            platform_name="linux", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.1,
            hard_timeout=0.2)
        backend.start()
        ops.descendants = 1

        def clear_later():
            time.sleep(0.05)
            ops.descendants = 0

        thread = threading.Thread(target=clear_later, daemon=True)
        thread.start()
        backend.close()
        thread.join(1.0)
        self.assertIn(("hard", 5153, 5153), ops.events)
        self.assertFalse(backend.is_alive())

    def test_posix_lingering_group_member_times_out(self):
        proc = FakeProc(pid=5154)
        ops = FakePosixOps()
        backend = self.make_backend(
            platform_name="linux", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.1,
            hard_timeout=0.08)
        backend.start()
        ops.descendants = 1
        with self.assertRaises(BackendCloseError) as ctx:
            backend.close()
        self.assertIn("descendant", str(ctx.exception))
        self.assertTrue(backend.is_alive())
        ops.descendants = 0
        backend.close()
        self.assertFalse(backend.is_alive())

    def test_windows_job_and_ctrl_break_graceful(self):
        proc = FakeProc(pid=6160)
        popen = FakePopen(proc)
        ops = FakeWindowsOps()
        backend = self.make_backend(
            platform_name="win32", ops=ops, popen=popen,
            command_builder=self.make_builder(), graceful_timeout=0.2,
            hard_timeout=0.5)
        backend.start()
        argv, kwargs = popen.calls[0]
        self.assertEqual(kwargs.get("creationflags"), 0x00000200)
        self.assertNotIn("start_new_session", kwargs)
        self.assertNotIn("pass_fds", kwargs)
        self.assertNotIn(LIFELINE_ENV, kwargs["env"])
        self.assertEqual(kwargs["env"]["COLI_ENGINE_NO_WINDOW"], "1")
        backend.close()
        self.assertEqual(ops.events[0], ("job", 6160))
        self.assertIn(("ctrl_break", 6160), ops.events)
        self.assertNotIn(("terminate_job", "FAKE-JOB"), ops.events)
        self.assertIn(("release_job", "FAKE-JOB"), ops.events)
        self.assertFalse(backend.is_alive())

    def test_windows_hard_ladder_terminates_job(self):
        proc = FakeProc(pid=6161)
        ops = FakeWindowsOps()
        ops.graceful_exits = False
        ops.hard_exits = True
        backend = self.make_backend(
            platform_name="win32", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.1,
            hard_timeout=0.5)
        backend.start()
        backend.close()
        self.assertIn(("terminate_job", "FAKE-JOB"), ops.events)
        self.assertLess(ops.events.index(("ctrl_break", 6161)),
                        ops.events.index(("terminate_job", "FAKE-JOB")))
        self.assertFalse(proc.alive)

    def test_windows_missing_console_signal_skips_graceful_wait(self):
        proc = FakeProc(pid=6162)
        ops = FakeWindowsOps()
        ops.deliver = False
        backend = self.make_backend(
            platform_name="win32", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=5.0,
            hard_timeout=0.5)
        backend.start()
        started = time.monotonic()
        backend.close()
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertIn(("terminate_job", "FAKE-JOB"), ops.events)
        self.assertFalse(proc.alive)

    def test_windows_unreaped_job_raises(self):
        proc = FakeProc(pid=6163)
        ops = FakeWindowsOps()
        ops.graceful_exits = False
        ops.hard_exits = False
        backend = self.make_backend(
            platform_name="win32", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.05,
            hard_timeout=0.05)
        backend.start()
        with self.assertRaises(BackendCloseError):
            backend.close()
        self.assertTrue(backend.is_alive())
        ops.hard_exits = True
        backend.close()
        self.assertFalse(backend.is_alive())
        self.assertIn(("release_job", "FAKE-JOB"), ops.events)

    def test_popen_failure_closes_lifeline_fds_once(self):
        closed = []
        real_close = os.close

        def close_recorder(fd):
            if fd in (7001, 7002):
                closed.append(fd)
                return
            real_close(fd)

        def failing_popen(argv, **kwargs):
            raise OSError("spawn refused")

        backend = self.make_backend(
            platform_name="linux", ops=FakePosixOps(),
            popen=failing_popen, command_builder=self.make_builder(),
            graceful_timeout=0.05, hard_timeout=0.05)
        with mock.patch.object(model_backend.os, "pipe",
                               return_value=(7001, 7002)), \
                mock.patch.object(model_backend.os, "close",
                                  side_effect=close_recorder):
            with self.assertRaises(BackendLoadError) as ctx:
                backend.start()
        self.assertIn("spawn refused", str(ctx.exception))
        self.assertEqual(closed.count(7001), 1,
                         "lifeline read fd must be closed exactly once")
        self.assertEqual(closed.count(7002), 1,
                         "lifeline write fd must be closed exactly once")

    def test_windows_job_early_failures_close_job_handle(self):
        fake_wintypes = types.SimpleNamespace(
            HANDLE=ctypes.c_void_p, DWORD=ctypes.c_uint32, BOOL=ctypes.c_int)

        class FakeK32:
            def __init__(self, set_ok, open_ok, assign_ok):
                self.set_ok = set_ok
                self.open_ok = open_ok
                self.assign_ok = assign_ok
                self.closed = []

            def CreateJobObjectW(self, a, b):
                return 4242

            def SetInformationJobObject(self, *args):
                return self.set_ok

            def OpenProcess(self, *args):
                return 99 if self.open_ok else 0

            def AssignProcessToJobObject(self, *args):
                return self.assign_ok

            def CloseHandle(self, handle):
                self.closed.append(handle)

        for set_ok, open_ok, assign_ok in (
                (False, False, False),
                (True, False, False),
                (True, True, False)):
            with self.subTest(set_ok=set_ok, open_ok=open_ok,
                              assign_ok=assign_ok):
                fake = FakeK32(set_ok, open_ok, assign_ok)
                with mock.patch.object(model_backend.sys, "platform", "win32"), \
                        mock.patch.object(
                            model_backend, "_win_kernel32",
                            return_value=(fake, fake_wintypes, ctypes)):
                    result = model_backend._create_kill_on_close_job(1234)
                self.assertIsNone(result)
                self.assertEqual(fake.closed.count(4242), 1,
                                 "job handle must be closed on early failure")
                if open_ok:
                    self.assertEqual(fake.closed.count(99), 1)

    def test_windows_missing_job_aborts_spawn_fail_closed(self):
        for job_value, job_error in ((None, None),
                                     (None, RuntimeError("job denied"))):
            with self.subTest(job_error=job_error):
                proc = FakeProc(pid=6170)
                ops = FakeWindowsOps()
                ops.job_value = job_value
                ops.job_error = job_error
                backend = self.make_backend(
                    platform_name="win32", ops=ops, popen=FakePopen(proc),
                    command_builder=self.make_builder(),
                    graceful_timeout=0.05, hard_timeout=0.05)
                with self.assertRaises(BackendLoadError) as ctx:
                    backend.start()
                self.assertIn("KILL_ON_JOB_CLOSE", str(ctx.exception))
                self.assertFalse(proc.alive)
                self.assertNotIn("release_job",
                                 [event[0] for event in ops.events])
                self.assertIs(backend.process, proc)
                self.assertFalse(backend.is_alive())

    def test_windows_real_ops_without_job_fail_closed(self):
        ops = model_backend.WindowsOps()
        self.assertTrue(ops.descendants_alive(1234, None, None))
        self.assertTrue(ops.descendants_alive(1234, None, 123456))
        proc = FakeProc(pid=99999999)
        backend = self.make_backend(
            platform_name="win32", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.05,
            hard_timeout=0.05)
        with self.assertRaises(BackendLoadError) as ctx:
            backend.start()
        self.assertIn("KILL_ON_JOB_CLOSE", str(ctx.exception))
        self.assertFalse(proc.alive)
        self.assertTrue(backend.is_alive(),
                        "liveness without a valid job must fail alive")

    def test_windows_descendant_in_job_triggers_terminate(self):
        proc = FakeProc(pid=6164)
        ops = FakeWindowsOps()
        ops.descendants = 1
        backend = self.make_backend(
            platform_name="win32", ops=ops, popen=FakePopen(proc),
            command_builder=self.make_builder(), graceful_timeout=0.05,
            hard_timeout=0.05)
        backend.start()
        with self.assertRaises(BackendCloseError):
            backend.close()
        self.assertIn(("terminate_job", "FAKE-JOB"), ops.events)
        self.assertTrue(backend.is_alive())


class LifelineMechanismTest(unittest.TestCase):
    def test_lifeline_watcher_fires_on_pipe_eof(self):
        read_fd, write_fd = os.pipe()
        fired = threading.Event()
        watcher = LifelineWatcher(read_fd, fired.set)
        watcher.start()
        self.assertFalse(fired.wait(0.05))
        os.close(write_fd)
        self.assertTrue(fired.wait(2.0), "pipe EOF did not fire watcher")
        watcher.join(2.0)

    def test_install_lifeline_without_env_is_noop(self):
        old = os.environ.pop(LIFELINE_ENV, None)
        try:
            self.assertIsNone(model_backend.install_lifeline_watcher())
        finally:
            if old is not None:
                os.environ[LIFELINE_ENV] = old

    def test_sitecustomize_source_references_watcher(self):
        self.assertIn("COLI_MANAGER_LIFELINE_FD",
                      model_backend.LIFELINE_SITECUSTOMIZE_SOURCE)
        self.assertIn("install_lifeline_watcher",
                      model_backend.LIFELINE_SITECUSTOMIZE_SOURCE)
        self.assertIn("os._exit(1)",
                      model_backend.LIFELINE_SITECUSTOMIZE_SOURCE)

    def _run_with_sitecustomize(self, fake_module_source, fd_env="123"):
        site_dir = tempfile.mkdtemp(prefix="sc_site_")
        fake_dir = tempfile.mkdtemp(prefix="sc_mod_")
        try:
            source = model_backend.LIFELINE_SITECUSTOMIZE_SOURCE
            if os.name != "posix":
                # Force the POSIX-only guard so Windows CI exercises the
                # actual sitecustomize failure body.
                source = source.replace('os.name == "posix"', "True")
            with open(os.path.join(site_dir, "sitecustomize.py"), "w",
                      encoding="utf-8") as handle:
                handle.write(source)
            with open(os.path.join(fake_dir, "model_backend.py"), "w",
                      encoding="utf-8") as handle:
                handle.write(fake_module_source)
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join([site_dir, fake_dir])
            env[LIFELINE_ENV] = fd_env
            return subprocess.run(
                [sys.executable, "-c", "print('STARTED', flush=True)"],
                env=env, cwd=fake_dir, capture_output=True, text=True,
                timeout=15)
        finally:
            shutil.rmtree(site_dir, ignore_errors=True)
            shutil.rmtree(fake_dir, ignore_errors=True)

    def test_sitecustomize_fails_closed_when_import_fails(self):
        result = self._run_with_sitecustomize(
            "raise RuntimeError('watcher import boom')\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("STARTED", result.stdout)
        self.assertIn("parent-death lifeline failed", result.stderr)
        self.assertIn("watcher import boom", result.stderr)

    def test_sitecustomize_fails_closed_when_install_raises(self):
        result = self._run_with_sitecustomize(
            "def install_lifeline_watcher():\n"
            "    raise RuntimeError('watcher install boom')\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("STARTED", result.stdout)
        self.assertIn("parent-death lifeline failed", result.stderr)
        self.assertIn("watcher install boom", result.stderr)

    def test_sitecustomize_fails_closed_when_watcher_missing(self):
        result = self._run_with_sitecustomize(
            "def install_lifeline_watcher():\n"
            "    return None\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("STARTED", result.stdout)
        self.assertIn("lifeline watcher was not installed", result.stderr)

    def test_sitecustomize_allows_startup_when_watcher_installs(self):
        result = self._run_with_sitecustomize(
            "class _Watcher:\n"
            "    pass\n"
            "def install_lifeline_watcher():\n"
            "    return _Watcher()\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("STARTED", result.stdout)


class RealChildTest(ServeBackendTestBase):
    def test_readiness_auth_and_busy_probe(self):
        busy_file = os.path.join(self.tmp, "busy.json")
        backend = self.make_backend(
            command_builder=self.make_builder(busy_file=busy_file))
        backend.start()
        self.assertTrue(backend.is_busy(), "not ready yet must fail busy")
        backend.wait_ready(4.0, lambda: False)
        self.assertTrue(backend.is_alive())
        self.assertFalse(backend.is_busy())
        self.assertTrue(os.path.isfile(backend.log_path))

        # Unauthenticated /health is public and omits scheduler internals;
        # our authenticated probe proves this is our child.
        status, public = http_get(backend.port)
        self.assertEqual(status, 200)
        self.assertEqual(public.get("status"), "ok")
        self.assertNotIn("scheduler", public)
        status, authed = backend._http_get_health()
        self.assertEqual(status, 200)
        self.assertEqual(authed["scheduler"]["active"], 0)
        self.assertEqual(authed["scheduler"]["queued"], 0)

        with open(busy_file, "w", encoding="utf-8") as handle:
            json.dump({"active": 1, "queued": 2}, handle)
        self.assertTrue(backend.is_busy())
        with open(busy_file, "w", encoding="utf-8") as handle:
            json.dump({"active": 0, "queued": 0}, handle)
        self.assertFalse(backend.is_busy())
        with open(busy_file, "w", encoding="utf-8") as handle:
            json.dump({"include_scheduler": False}, handle)
        self.assertTrue(backend.is_busy())
        with open(busy_file, "w", encoding="utf-8") as handle:
            json.dump({"http_status": 500}, handle)
        self.assertTrue(backend.is_busy())
        with open(busy_file, "w", encoding="utf-8") as handle:
            json.dump({"invalid_json": True}, handle)
        self.assertTrue(backend.is_busy())

        backend.close()
        self.assertFalse(backend.is_alive())
        self.assertTrue(backend.is_busy())
        backend.close()  # idempotent

    def test_log_file_does_not_deadlock_on_large_output(self):
        backend = self.make_backend(
            command_builder=self.make_builder(log_bytes=200000,
                                              stderr_bytes=50000),
            http_timeout=0.2, ready_poll_interval=0.02)
        backend.start()
        backend.wait_ready(5.0, lambda: False)
        self.assertTrue(backend.is_alive())
        size = os.path.getsize(backend.log_path)
        self.assertGreaterEqual(size, 250000)
        backend.close()

    def test_premature_exit_reports_code_and_log(self):
        backend = self.make_backend(
            command_builder=self.make_builder(exit_code=7))
        backend.start()
        started = time.monotonic()
        with self.assertRaises(BackendLoadError) as ctx:
            backend.wait_ready(4.0, lambda: False)
        self.assertLess(time.monotonic() - started, 2.0)
        message = str(ctx.exception)
        self.assertIn("7", message)
        self.assertIn("fatal boom", message)
        self.assertFalse(backend.is_alive())
        backend.close()

    def test_timeout_during_load_kills_child(self):
        backend = self.make_backend(
            command_builder=self.make_builder(start_delay=10.0),
            graceful_timeout=0.5, http_timeout=0.1)
        backend.start()
        pid = backend.process.pid
        started = time.monotonic()
        with self.assertRaises(BackendLoadError) as ctx:
            backend.wait_ready(0.25, lambda: False)
        self.assertLess(time.monotonic() - started, 2.5)
        self.assertIn("timed out", str(ctx.exception))
        self.assertFalse(backend.is_alive())
        self.assertFalse(pid_alive(pid))
        backend.close()

    def test_stop_request_during_load_kills_child(self):
        backend = self.make_backend(
            command_builder=self.make_builder(start_delay=10.0),
            graceful_timeout=0.5, http_timeout=0.1)
        stop = threading.Event()
        backend.start()
        outcome = {}

        def run():
            try:
                backend.wait_ready(5.0, stop.is_set)
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        time.sleep(0.1)
        stop.set()
        thread.join(3.0)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome.get("error"), BackendLoadError)
        self.assertIn("stopped", str(outcome["error"]))
        self.assertFalse(backend.is_alive())
        backend.close()

    def test_graceful_close_on_signal(self):
        signal_file = os.path.join(self.tmp, "sig")
        busy_file = os.path.join(self.tmp, "busy.json")
        backend = self.make_backend(
            command_builder=self.make_builder(busy_file=busy_file),
            graceful_timeout=3.0, hard_timeout=2.0)
        backend.start()
        backend.wait_ready(4.0, lambda: False)
        backend.close()
        self.assertFalse(backend.is_alive())
        self.assertEqual(backend.process.returncode, 0)
        self.assertTrue(os.path.isfile(busy_file + ".signal"))

    def test_hard_close_kills_signal_ignoring_child_and_grandchild(self):
        pid_file = os.path.join(self.tmp, "grandchild.pid")
        backend = self.make_backend(
            command_builder=self.make_builder(ignore_signals=True,
                                              spawn_grandchild=pid_file),
            graceful_timeout=0.2, hard_timeout=3.0, http_timeout=0.1)
        backend.start()
        backend.wait_ready(4.0, lambda: False)
        wait_until(lambda: os.path.isfile(pid_file), timeout=2.0)
        with open(pid_file, "r", encoding="utf-8") as handle:
            grandchild_pid = int(handle.read().strip())
        self.assertTrue(pid_alive(grandchild_pid))
        backend.close()
        self.assertFalse(backend.is_alive())
        self.assertNotEqual(backend.process.returncode, 0)
        wait_until(lambda: not pid_alive(grandchild_pid), timeout=3.0,
                   message="grandchild survived hard close")

    def test_bind_conflict_retries_fresh_port(self):
        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        occupied_port = occupied.getsockname()[1]
        self.addCleanup(occupied.close)

        ports = [occupied_port]

        def allocator(host):
            if ports:
                return ports.pop(0)
            return allocate_loopback_port(host)

        backend = self.make_backend(
            command_builder=self.make_builder(),
            port_allocator=allocator, max_port_attempts=3,
            http_timeout=0.1, ready_poll_interval=0.02)
        backend.start()
        backend.wait_ready(5.0, lambda: False)
        self.assertNotEqual(backend.port, occupied_port)
        self.assertTrue(backend.is_alive())
        backend.close()

    def test_foreign_listener_retries_fresh_port(self):
        import http.server

        class ForeignHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        foreign = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), ForeignHandler)
        foreign_port = foreign.server_address[1]
        thread = threading.Thread(target=foreign.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(foreign.server_close)
        self.addCleanup(foreign.shutdown)

        ports = [foreign_port]
        attempts = []

        def allocator(host):
            if ports:
                return ports.pop(0)
            return allocate_loopback_port(host)

        def builder(spec, port):
            attempts.append(port)
            argv = [sys.executable, self.child_script,
                    "--port", str(port), "--model-id", spec.id]
            if port == foreign_port:
                argv.append("--no-bind")
            return argv

        backend = self.make_backend(
            command_builder=builder, port_allocator=allocator,
            max_port_attempts=3, http_timeout=0.1,
            ready_poll_interval=0.02, graceful_timeout=1.0)
        backend.start()
        backend.wait_ready(6.0, lambda: False)
        self.assertEqual(attempts, [foreign_port, backend.port])
        self.assertNotEqual(backend.port, foreign_port)
        self.assertEqual(http_get(backend.port)[1]["status"], "ok")
        backend.close()


class SupervisorIntegrationTest(ServeBackendTestBase):
    def test_supervisor_switches_and_shuts_down_real_fake_children(self):
        spec_a = make_spec("model-a")
        spec_b = make_spec("model-b")
        registry = ModelRegistry(entries=[spec_a, spec_b],
                                 roots=("/fake/models",))
        created = []
        options = dict(
            log_dir=self.log_dir, command_builder=self.make_builder(),
            http_timeout=0.15, ready_poll_interval=0.02,
            graceful_timeout=1.5, hard_timeout=2.0,
        )

        def factory(spec):
            backend = ServeBackend(spec, **options)
            created.append(backend)
            backend.start()
            return backend

        sup = ModelSupervisor(
            registry, factory, idle_timeout=60.0, max_queue=4,
            queue_timeout=10.0, load_timeout=10.0, drain_timeout=5.0,
            poll_interval=0.01)
        self.addCleanup(sup.shutdown, 3.0)
        lease_a = sup.acquire("model-a")
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")
        lease_a.release()
        lease_b = sup.acquire("model-b")
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-b")
        self.assertFalse(created[0].is_alive())
        self.assertTrue(created[1].is_alive())
        lease_b.release()
        sup.shutdown(3.0)
        self.assertFalse(created[1].is_alive())


if __name__ == "__main__":
    unittest.main()
