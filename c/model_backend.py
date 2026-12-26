"""Real process backend for the opt-in model manager.

S3a: launches one `coli serve` child per model on a private loopback port and
implements the BackendHandle contract used by model_manager.ModelSupervisor.
It owns only process lifecycle and tiny HTTP health probes; HTTP request
proxying belongs to the gateway edge (S3b).
"""

import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

from model_manager import BackendCloseError, BackendHandle, BackendLoadError


DEFAULT_HOST = "127.0.0.1"
DEFAULT_COLI_DIR = os.path.dirname(os.path.abspath(__file__))
LIFELINE_ENV = "COLI_MANAGER_LIFELINE_FD"
LIFELINE_SITECUSTOMIZE_SOURCE = '''"""Parent-death lifeline for a manager-owned coli child (POSIX)."""
import os
import sys

if os.environ.get("COLI_MANAGER_LIFELINE_FD") and os.name == "posix":
    try:
        from model_backend import install_lifeline_watcher
        _watcher = install_lifeline_watcher()
        if _watcher is None:
            raise RuntimeError("lifeline watcher was not installed")
    except Exception as _error:
        try:
            sys.stderr.write(
                "colibri: parent-death lifeline failed, refusing to start: %s\\n"
                % (_error,))
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(1)
'''

_BIND_ERROR_MARKERS = (
    "address already in use",
    "eaddrinuse",
    "winerror 10048",
    "errno 98",
    "errno 48",
    "10048",
)


# ----------------------------------------------------------------------
# Parent-death lifeline (POSIX pipe EOF), importable from sitecustomize
# ----------------------------------------------------------------------

class LifelineWatcher(threading.Thread):
    """Block on a pipe read end and run on_eof once the writer disappears.

    The manager holds the pipe write end for the child's lifetime. If the
    manager is killed (including SIGKILL), the kernel closes that write end,
    os.read returns b"", and the watcher kills the child's process group.
    """

    def __init__(self, fd, on_eof):
        super().__init__(name="colibri-lifeline", daemon=True)
        self._fd = int(fd)
        self._on_eof = on_eof

    def run(self):
        try:
            while True:
                try:
                    chunk = os.read(self._fd, 64)
                except OSError:
                    break
                if not chunk:
                    break
        finally:
            try:
                os.close(self._fd)
            except OSError:
                pass
        try:
            self._on_eof()
        except Exception:
            os._exit(137)


def _default_lifeline_eof():
    if os.name == "posix":
        try:
            os.killpg(os.getpgrp(), signal.SIGKILL)
            return
        except Exception:
            pass
    os._exit(137)


def install_lifeline_watcher():
    """Start the parent-death watcher from an inherited lifeline pipe fd."""
    text = os.environ.get(LIFELINE_ENV)
    if not text or os.name != "posix":
        return None
    try:
        fd = int(text)
    except ValueError:
        return None
    watcher = LifelineWatcher(fd, _default_lifeline_eof)
    watcher.start()
    return watcher


# ----------------------------------------------------------------------
# Platform operations (mocked per platform in tests)
# ----------------------------------------------------------------------

class PosixOps:
    name = "posix"

    def uses_lifeline(self):
        return True

    def spawn_kwargs(self, lifeline_fd=None):
        kwargs = {"start_new_session": True}
        if lifeline_fd is not None:
            kwargs["pass_fds"] = (lifeline_fd,)
        return kwargs

    def after_spawn(self, proc, pid):
        return None

    def graceful_signal(self, proc, pid, pgid):
        try:
            os.kill(pid, signal.SIGTERM)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            return False

    def hard_kill(self, proc, pid, pgid, job):
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
                return
            except ProcessLookupError:
                return
            except OSError:
                pass
        try:
            proc.kill()
        except OSError:
            pass

    def descendants_alive(self, pid, pgid, job):
        if pgid is None:
            return False
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def release_job(self, job):
        pass


class WindowsOps:
    name = "win32"

    def uses_lifeline(self):
        return False

    def spawn_kwargs(self, lifeline_fd=None):
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        return {"creationflags": flags}

    def after_spawn(self, proc, pid):
        job = _create_kill_on_close_job(pid)
        if not job:
            raise BackendLoadError(
                "failed to create/assign a KILL_ON_JOB_CLOSE job for "
                f"pid {pid}")
        return job

    def graceful_signal(self, proc, pid, pgid):
        try:
            os.kill(pid, signal.CTRL_BREAK_EVENT)
            return True
        except (OSError, ValueError, AttributeError):
            return False

    def hard_kill(self, proc, pid, pgid, job):
        if job and _terminate_job(job):
            return
        try:
            proc.kill()
        except OSError:
            pass

    def descendants_alive(self, pid, pgid, job):
        # Fail closed: without a valid KILL_ON_JOB_CLOSE job we cannot prove
        # that a native engine/helper did not outlive the Python child.
        if not job:
            return True
        count = _job_active_processes(job)
        if count is None:
            return True
        return count > 0

    def release_job(self, job):
        if job:
            _close_job_handle(job)


def _default_ops(platform_name):
    if platform_name == "win32":
        return WindowsOps()
    return PosixOps()


# ----------------------------------------------------------------------
# Windows Job Object helpers (KILL_ON_JOB_CLOSE)
# ----------------------------------------------------------------------

def _win_kernel32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetInformationJobObject.restype = wintypes.BOOL
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateJobObject.restype = wintypes.BOOL
    k32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    k32.QueryInformationJobObject.restype = wintypes.BOOL
    return k32, wintypes, ctypes


def _create_kill_on_close_job(pid):
    """Create a KILL_ON_JOB_CLOSE job and assign pid to it; return handle or None."""
    if sys.platform != "win32" or not pid:
        return None
    try:
        k32, wintypes, ctypes = _win_kernel32()

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [("ReadOperationCount", ctypes.c_ulonglong),
                        ("WriteOperationCount", ctypes.c_ulonglong),
                        ("OtherOperationCount", ctypes.c_ulonglong),
                        ("ReadTransferCount", ctypes.c_ulonglong),
                        ("WriteTransferCount", ctypes.c_ulonglong),
                        ("OtherTransferCount", ctypes.c_ulonglong)]

        class BASIC_LIMIT(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                        ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED_LIMIT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC_LIMIT),
                        ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        success = False
        try:
            info = EXTENDED_LIMIT()
            info.BasicLimitInformation.LimitFlags = 0x00002000
            if not k32.SetInformationJobObject(
                    job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                return None
            process = k32.OpenProcess(0x0100 | 0x0001, False, int(pid))
            if not process:
                return None
            try:
                if not k32.AssignProcessToJobObject(job, process):
                    return None
            finally:
                k32.CloseHandle(process)
            success = True
            return int(job)
        except Exception:
            return None
        finally:
            if not success:
                try:
                    k32.CloseHandle(job)
                except Exception:
                    pass
    except Exception:
        return None


def _terminate_job(job):
    if sys.platform != "win32" or not job:
        return False
    try:
        k32, wintypes, ctypes = _win_kernel32()
        return bool(k32.TerminateJobObject(wintypes.HANDLE(int(job)), 1))
    except Exception:
        return False


def _job_active_processes(job):
    if sys.platform != "win32" or not job:
        return None
    try:
        k32, wintypes, ctypes = _win_kernel32()

        class BASIC_ACCOUNTING(ctypes.Structure):
            _fields_ = [("TotalUserTime", ctypes.c_longlong),
                        ("TotalKernelTime", ctypes.c_longlong),
                        ("ThisPeriodTotalUserTime", ctypes.c_longlong),
                        ("ThisPeriodTotalKernelTime", ctypes.c_longlong),
                        ("TotalPageFaultCount", wintypes.DWORD),
                        ("TotalProcesses", wintypes.DWORD),
                        ("ActiveProcesses", wintypes.DWORD),
                        ("TotalTerminatedProcesses", wintypes.DWORD)]

        info = BASIC_ACCOUNTING()
        ok = k32.QueryInformationJobObject(
            wintypes.HANDLE(int(job)), 1, ctypes.byref(info),
            ctypes.sizeof(info), None)
        if not ok:
            return None
        return int(info.ActiveProcesses)
    except Exception:
        return None


def _close_job_handle(job):
    if sys.platform != "win32" or not job:
        return
    try:
        k32, wintypes, ctypes = _win_kernel32()
        k32.CloseHandle(wintypes.HANDLE(int(job)))
    except Exception:
        pass


# ----------------------------------------------------------------------
# Command, port and HTTP helpers
# ----------------------------------------------------------------------

def default_argv(spec, port, *, python=None, coli_path=None, host=DEFAULT_HOST):
    """Build the exact argv for one `coli serve` child."""
    python = python or sys.executable
    coli_path = coli_path or os.path.join(DEFAULT_COLI_DIR, "coli")
    return [
        str(python),
        str(coli_path),
        "serve",
        "--model", spec.path,
        "--host", host,
        "--port", str(int(port)),
        "--model-id", spec.id,
        "--ctx", str(int(spec.context)),
        *list(spec.args),
    ]


def allocate_loopback_port(host=DEFAULT_HOST):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _is_nonneg_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# ----------------------------------------------------------------------
# BackendHandle implementation
# ----------------------------------------------------------------------

class ServeBackend(BackendHandle):
    """BackendHandle around one manager-owned `coli serve` child process."""

    def __init__(self, spec, *, host=DEFAULT_HOST, python=None, coli_path=None,
                 cwd=None, command_builder=None, base_env=None, log_dir=None,
                 platform_name=None, ops=None, popen=subprocess.Popen,
                 port_allocator=allocate_loopback_port,
                 clock=time.monotonic, sleep=time.sleep,
                 api_key_factory=None, http_timeout=0.5,
                 ready_poll_interval=0.05, graceful_timeout=40.0,
                 hard_timeout=10.0, max_port_attempts=3,
                 enable_lifeline=True, log=None):
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("model backend host must be loopback (127.0.0.1)")
        self.model_id = spec.id
        self.spec = spec
        self._host = host
        self._python = python or sys.executable
        self._coli_path = coli_path or os.path.join(DEFAULT_COLI_DIR, "coli")
        self._cwd = cwd or DEFAULT_COLI_DIR
        self._command_builder = command_builder
        self._base_env = None if base_env is None else dict(base_env)
        self._log_dir = log_dir
        self._platform_name = platform_name or sys.platform
        self._ops = ops or _default_ops(self._platform_name)
        self._popen = popen
        self._port_allocator = port_allocator
        self._clock = clock
        self._sleep = sleep
        self._api_key_factory = api_key_factory or (
            lambda: secrets.token_urlsafe(24))
        self._http_timeout = float(http_timeout)
        self._ready_poll_interval = float(ready_poll_interval)
        self._graceful_timeout = float(graceful_timeout)
        self._hard_timeout = float(hard_timeout)
        self._max_port_attempts = max(1, int(max_port_attempts))
        self._enable_lifeline = bool(enable_lifeline)
        self._log = log

        self._close_lock = threading.RLock()
        self._attempt = 0
        self._spawn_token = 0
        self._process = None
        self._pid = None
        self._pgid = None
        self._job = None
        self._lifeline_write_fd = None
        self._lifeline_dir = None
        self._ready = False
        self._finished = False
        self.port = None
        self.api_key = None
        self.log_path = None
        self.command = None
        self.env = None

    # Public inspectable aliases.
    @property
    def process(self):
        return self._process

    # --------------------------------------------------------------
    # Start / readiness
    # --------------------------------------------------------------

    def start(self):
        """Allocate a port and spawn the first child attempt."""
        if self._process is not None:
            raise BackendLoadError(
                f"backend {self.model_id!r} was already started")
        self._spawn_attempt()

    def _spawn_attempt(self):
        with self._close_lock:
            self._attempt += 1
            self._spawn_token += 1
            self._process = None
            self._pid = None
            self._pgid = None
            self._job = None
            self._lifeline_write_fd = None
            self._ready = False
            self._finished = False
            port = self._port_allocator(self._host)
            if not isinstance(port, int) or isinstance(port, bool) \
                    or port < 1 or port > 65535:
                raise BackendLoadError(
                    f"port allocator returned invalid port {port!r}")
            api_key = self._api_key_factory()
            if not isinstance(api_key, str) or not api_key:
                raise BackendLoadError("api key factory returned no key")
            if self._command_builder is not None:
                argv = list(self._command_builder(self.spec, port))
            else:
                argv = default_argv(self.spec, port, python=self._python,
                                    coli_path=self._coli_path,
                                    host=self._host)
            if not argv or not all(isinstance(a, str) for a in argv):
                raise BackendLoadError("command builder must return str argv")

            log_dir = self._log_dir or os.path.join(
                tempfile.gettempdir(), "colibri-model-manager-logs")
            try:
                os.makedirs(log_dir, exist_ok=True)
            except OSError as exc:
                raise BackendLoadError(
                    f"cannot create backend log directory {log_dir!r}: {exc}")
            log_path = os.path.join(log_dir, f"{self.spec.id}-{port}.log")

            env = (self._base_env.copy() if self._base_env is not None
                   else os.environ.copy())
            for key, value in self.spec.env.items():
                env[str(key)] = str(value)
            # Manager invariants are applied LAST and cannot be overridden.
            env["COLI_IDLE_TIMEOUT"] = "0"
            env["COLI_API_KEY"] = api_key
            if self._platform_name == "win32":
                env["COLI_ENGINE_NO_WINDOW"] = "1"

            read_fd = None
            write_fd = None
            lifeline_dir = None
            log_handle = None
            proc = None
            spawn_error = None
            try:
                if self._enable_lifeline and self._ops.uses_lifeline():
                    read_fd, write_fd = os.pipe()
                    lifeline_dir = self._ensure_lifeline_dir()
                    existing = env.get("PYTHONPATH")
                    prefix = [lifeline_dir, DEFAULT_COLI_DIR]
                    if existing:
                        prefix.append(existing)
                    env["PYTHONPATH"] = os.pathsep.join(prefix)
                    env[LIFELINE_ENV] = str(read_fd)
                spawn_kwargs = dict(self._ops.spawn_kwargs(read_fd))
                log_handle = open(log_path, "ab", buffering=0)
                proc = self._popen(
                    argv,
                    cwd=str(self._cwd),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    **spawn_kwargs,
                )
            except Exception as exc:
                spawn_error = exc
            finally:
                if log_handle is not None:
                    try:
                        log_handle.close()
                    except OSError:
                        pass
                if read_fd is not None:
                    try:
                        os.close(read_fd)
                    except OSError:
                        pass
            if spawn_error is not None:
                if write_fd is not None:
                    try:
                        os.close(write_fd)
                    except OSError:
                        pass
                self._lifeline_dir = lifeline_dir or self._lifeline_dir
                self._finalize_resources()
                raise BackendLoadError(
                    f"failed to start backend {self.model_id!r}: "
                    f"{spawn_error}") from spawn_error

            self.port = port
            self.api_key = api_key
            self.log_path = log_path
            self.command = list(argv)
            self.env = env
            self._process = proc
            self._pid = getattr(proc, "pid", None)
            self._pgid = self._pid if self._platform_name != "win32" else None
            self._lifeline_write_fd = write_fd
            self._lifeline_dir = lifeline_dir
            job = None
            job_error = None
            try:
                job = self._ops.after_spawn(proc, self._pid)
            except Exception as exc:
                job_error = exc
            if (job_error is None and self._platform_name == "win32"
                    and not job):
                job_error = RuntimeError(
                    "manager KILL_ON_JOB_CLOSE job is missing")
            if job_error is not None:
                self._job = None
                reaped = self._abort_spawned_child(proc)
                suffix = "" if reaped else "; child was not confirmed reaped"
                message = (f"failed to start backend {self.model_id!r}: "
                           f"KILL_ON_JOB_CLOSE job setup failed: "
                           f"{job_error}{suffix}")
                if isinstance(job_error, BaseException):
                    raise BackendLoadError(message) from job_error
                raise BackendLoadError(message)
            self._job = job
            if self._log is not None:
                self._log(
                    f"spawned {self.model_id!r} pid={self._pid} port={port} "
                    f"log={log_path}")

    def _abort_spawned_child(self, proc):
        """Kill a just-spawned child whose backend setup failed."""
        try:
            self._ops.hard_kill(proc, self._pid, self._pgid, None)
        except Exception:
            pass
        self._close_lifeline_write()
        reaped = self._wait_exit(proc, min(self._hard_timeout, 2.0))
        if not reaped:
            try:
                proc.kill()
            except Exception:
                pass
            reaped = self._wait_exit(proc, 0.2)
        self._finalize_resources()
        self._ready = False
        if reaped and not self._descendants_alive():
            self._finished = True
        return reaped

    def _ensure_lifeline_dir(self):
        if self._lifeline_dir is None:
            directory = tempfile.mkdtemp(prefix="colibri-lifeline-")
            path = os.path.join(directory, "sitecustomize.py")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(LIFELINE_SITECUSTOMIZE_SOURCE)
            self._lifeline_dir = directory
        return self._lifeline_dir

    def wait_ready(self, timeout, should_stop):
        timeout = float(timeout)
        deadline = self._clock() + timeout
        attempt = 1
        while True:
            if self._process is None:
                raise BackendLoadError(
                    f"backend {self.model_id!r} was not started")
            if should_stop():
                self._abort_load("stopped during load")
            outcome = self._probe_outcome()
            if outcome == "ready":
                self._ready = True
                return
            if outcome in ("bind_error", "foreign"):
                if attempt >= self._max_port_attempts:
                    if outcome == "bind_error":
                        message = (f"backend {self.model_id!r} could not bind a "
                                   f"private port after {attempt} attempts")
                    else:
                        message = (f"port {self.port} answered by a foreign "
                                   f"listener after {attempt} attempts")
                    self._abort_load(message)
                try:
                    self._close_with(min(self._graceful_timeout, 2.0),
                                     self._hard_timeout)
                except BackendCloseError as exc:
                    raise BackendLoadError(
                        f"could not close child after {outcome}: {exc}"
                    ) from exc
                attempt += 1
                self._spawn_attempt()
                continue
            if outcome == "exited":
                code = self._exit_code()
                tail = self._log_tail().strip().replace("\r", "")
                tail = tail.replace("\n", " | ")
                if tail:
                    message = (f"backend {self.model_id!r} exited before ready "
                               f"(code {code}): {tail}")
                else:
                    message = (f"backend {self.model_id!r} exited before ready "
                               f"(code {code})")
                self._abort_load(message)
            if should_stop():
                self._abort_load("stopped during load")
            remaining = deadline - self._clock()
            if remaining <= 0:
                self._abort_load(
                    f"timed out after {timeout:g}s waiting for backend "
                    f"{self.model_id!r} readiness")
            self._sleep(min(self._ready_poll_interval, remaining))

    def _probe_outcome(self):
        proc = self._process
        if proc is None:
            return "exited"
        if proc.poll() is not None:
            tail = self._log_tail().lower()
            if any(marker in tail for marker in _BIND_ERROR_MARKERS):
                return "bind_error"
            return "exited"
        status, payload = self._http_get_health()
        if status is None:
            return "pending"
        if status == 200 and isinstance(payload, dict):
            if payload.get("status") == "ok":
                if payload.get("engine_loaded", True) is False:
                    return "pending"
                scheduler = payload.get("scheduler")
                if (isinstance(scheduler, dict)
                        and _is_nonneg_int(scheduler.get("active"))
                        and _is_nonneg_int(scheduler.get("queued"))):
                    if proc.poll() is not None:
                        return "exited"
                    return "ready"
                return "foreign"
            return "pending"
        if status in (401, 403, 404):
            return "foreign"
        if status >= 500:
            return "pending"
        return "foreign"

    def _exit_code(self):
        proc = self._process
        if proc is None:
            return None
        return proc.poll()

    def _log_tail(self, limit=8192):
        path = self.log_path
        if not path:
            return ""
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as handle:
                if size > limit:
                    handle.seek(size - limit)
                data = handle.read(limit)
            return data.decode("utf-8", "replace")
        except OSError:
            return ""

    def _abort_load(self, message):
        try:
            self._close_with(min(self._graceful_timeout, 2.0),
                             self._hard_timeout)
        except BackendCloseError as exc:
            message = f"{message}; cleanup failed: {exc}"
        raise BackendLoadError(message)

    def _http_get_health(self):
        """Return (status, payload) or (None, None) when unreachable."""
        conn = None
        try:
            conn = http.client.HTTPConnection(
                self._host, self.port, timeout=self._http_timeout)
            conn.request(
                "GET", "/health",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Accept": "application/json",
                },
            )
            response = conn.getresponse()
            body = response.read(65536)
            status = response.status
        except (OSError, TimeoutError, http.client.HTTPException):
            return None, None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            payload = None
        return status, payload

    # --------------------------------------------------------------
    # Liveness / busy probes
    # --------------------------------------------------------------

    def main_exited(self):
        """True once the main child process exited, even if descendants live."""
        with self._close_lock:
            if self._finished:
                return True
            proc = self._process
            if proc is None:
                return True
            return proc.poll() is not None

    def is_alive(self):
        """Close-time reaping proof: main child or any descendant still alive."""
        with self._close_lock:
            if self._finished:
                return False
            proc = self._process
            if proc is None:
                return False
            if proc.poll() is None:
                return True
            return self._descendants_alive()

    def is_busy(self):
        """Fail-busy: unknown/unauthed probes are treated as busy."""
        with self._close_lock:
            if (not self._ready or self._finished
                    or self._process is None
                    or self._process.poll() is not None):
                return True
            host, port, key = self._host, self.port, self.api_key
        conn = None
        try:
            conn = http.client.HTTPConnection(
                host, port, timeout=self._http_timeout)
            conn.request(
                "GET", "/health",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                },
            )
            response = conn.getresponse()
            body = response.read(65536)
            status = response.status
        except (OSError, TimeoutError, http.client.HTTPException):
            return True
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
        if status != 200:
            return True
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return True
        if not isinstance(payload, dict):
            return True
        scheduler = payload.get("scheduler")
        if not isinstance(scheduler, dict):
            return True
        active = scheduler.get("active")
        queued = scheduler.get("queued")
        if not _is_nonneg_int(active) or not _is_nonneg_int(queued):
            return True
        return (active + queued) > 0

    def _descendants_alive(self):
        try:
            return bool(self._ops.descendants_alive(
                self._pid, self._pgid, self._job))
        except Exception:
            return True

    # --------------------------------------------------------------
    # Stop / reap ladder
    # --------------------------------------------------------------

    def close(self):
        with self._close_lock:
            self._close_locked(self._graceful_timeout, self._hard_timeout)

    def _close_with(self, graceful_timeout, hard_timeout):
        with self._close_lock:
            self._close_locked(graceful_timeout, hard_timeout)

    def _close_locked(self, graceful_timeout, hard_timeout):
        if self._finished:
            return
        proc = self._process
        if proc is None:
            self._finalize_resources()
            self._finished = True
            return
        reaped = proc.poll() is not None
        if not reaped:
            delivered = False
            try:
                delivered = bool(self._ops.graceful_signal(
                    proc, self._pid, self._pgid))
            except Exception:
                delivered = False
            if delivered:
                reaped = self._wait_exit(proc, graceful_timeout)
            if not reaped:
                try:
                    self._ops.hard_kill(proc, self._pid, self._pgid, self._job)
                except Exception:
                    pass
                self._close_lifeline_write()
                reaped = self._wait_exit(proc, hard_timeout)
        if not reaped:
            raise BackendCloseError(
                f"backend {self.model_id!r} process {self._pid} did not exit")

        # The child is reaped; make sure no descendant (native engine,
        # re-exec, helper) survived in its process group / job.
        deadline = self._clock() + hard_timeout
        while self._descendants_alive():
            try:
                self._ops.hard_kill(proc, self._pid, self._pgid, self._job)
            except Exception:
                pass
            self._close_lifeline_write()
            if self._clock() >= deadline:
                raise BackendCloseError(
                    f"backend {self.model_id!r} left live descendant processes "
                    f"after close")
            self._sleep(min(0.05, max(deadline - self._clock(), 0.001)))

        self._close_lifeline_write()
        job, self._job = self._job, None
        try:
            self._ops.release_job(job)
        except Exception:
            pass
        self._ready = False
        self._finalize_resources()
        self._finished = True

    def _wait_exit(self, proc, timeout):
        try:
            proc.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return proc.poll() is not None
        except OSError:
            return proc.poll() is not None

    def _close_lifeline_write(self):
        fd, self._lifeline_write_fd = self._lifeline_write_fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def _finalize_resources(self):
        self._close_lifeline_write()
        directory, self._lifeline_dir = self._lifeline_dir, None
        if directory:
            shutil.rmtree(directory, ignore_errors=True)


class ServeBackendFactory:
    """backend_factory for ModelSupervisor: `factory(spec) -> ServeBackend`."""

    def __init__(self, **options):
        self._options = options

    def __call__(self, spec):
        backend = ServeBackend(spec, **self._options)
        backend.start()
        return backend
