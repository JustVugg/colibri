"""Opt-in engine residency timeout; the HTTP gateway remains available."""

import contextlib
import threading
import time


class IdleEngineError(RuntimeError):
    pass


class IdleEngineLifecycle:
    def __init__(self, timeout, start, install, current, busy, swap_lock,
                 stopping, log=lambda message: None, clock=time.monotonic):
        self.timeout = timeout
        self.start = start
        self.install = install
        self.current = current
        self.busy = busy
        self.swap_lock = swap_lock
        self.stopping = stopping
        self.log = log
        self.clock = clock
        self.lock = threading.RLock()
        self.users = 0
        self.state = "loaded"
        self.last_used = clock()

    @contextlib.contextmanager
    def request(self):
        # This lease covers the whole response, including streaming and queueing.
        # Loading and closing share the lock; only one request can wake the model.
        with self.lock:
            if self.stopping.is_set():
                raise IdleEngineError("The inference service is shutting down.")
            if self.state == "unloading":
                raise IdleEngineError("The idle engine is still stopping; retry shortly.")
            self.users += 1
            try:
                if self.state == "unloaded":
                    self.state = "loading"
                    self.log("loading the engine for a new request")
                    fresh = None
                    try:
                        fresh = self.start()
                        with self.swap_lock:
                            if self.stopping.is_set():
                                raise IdleEngineError("The inference service is shutting down.")
                            self.install(fresh)
                        fresh = None
                        self.state = "loaded"
                        self.log("the engine is loaded")
                    except Exception as error:
                        self.state = "unloaded"
                        if fresh is not None:
                            fresh.close()
                        raise IdleEngineError(f"The engine could not be loaded: {error}") from error
            except BaseException:
                self.users -= 1
                self.last_used = self.clock()
                raise
        try:
            yield
        finally:
            with self.lock:
                self.users -= 1
                self.last_used = self.clock()

    def watch(self, alive):
        """True means the regular crash watchdog should inspect this engine."""
        with self.lock:
            if self.stopping.is_set():
                return False
            if self.state == "unloading":
                process = getattr(self.current(), "process", None)
                if process is None or process.poll() is not None:
                    self.state = "unloaded"
                return False
            if self.state != "loaded":
                return False
            engine = self.current()
            if not alive(engine):
                return True       # preserve the gateway's existing crash recovery
            if self.users or self.busy(engine):
                # A cancelled HTTP request can end before its engine turn drains.
                self.last_used = self.clock()
                return True
            if self.clock() - self.last_used < self.timeout:
                return True
            with self.swap_lock:
                if self.stopping.is_set():
                    return False
                self.state = "unloading"
                try:
                    engine.close()
                    process = getattr(engine, "process", None)
                    if process is not None and process.poll() is None:
                        raise IdleEngineError("The idle engine is still stopping.")
                except Exception:
                    # Keep the watchdog away from deliberate teardown; retry only
                    # after the process has actually exited, never over live weights.
                    self.state = "unloading"
                    raise
                self.state = "unloaded"
            self.log(f"unloaded the engine after {self.timeout:g} seconds idle")
            return False
