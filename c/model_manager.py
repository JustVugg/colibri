"""Supervisor core for the opt-in OpenAI-compatible model manager.

This module owns cross-model request leases, serialized model switches, idle
unloading and shutdown for a registry of models described by model_registry.
It is dependency-free (stdlib only) and has no knowledge of HTTP or child
process launching: the process launcher and readiness probes are injected via
a backend factory producing BackendHandle objects.

Policy summary:
- A request holds a Lease for the whole response, including streaming.
- Same-target concurrent arrivals coalesce onto one load/switch transition.
- Steady-state requests for the resident READY model take leases directly.
- A switch is serialized behind a bounded FIFO and requires active leases == 0
  and the backend busy probe to report drained before the old backend is
  closed and reaped. A new backend is only started after the old one is
  confirmed dead, so two GPU backends never overlap.
- Once a transition is committed (state LOADING or DRAINING entered), it
  finishes even if the initiating client disconnects or times out. Waiters
  that are still queued may withdraw before commit.
- The idle timer advances only when a real inference lease completes or while
  the backend reports busy draining, never on probes or status reads.
"""

import threading
import time
from collections import deque


# Manager states.
EMPTY = "EMPTY"
LOADING = "LOADING"
READY = "READY"
DRAINING = "DRAINING"
STOPPING = "STOPPING"
UNLOADING = "UNLOADING"
SHUTTING_DOWN = "SHUTTING_DOWN"


class ManagerError(Exception):
    """Base class for supervisor errors."""


class ModelNotFoundError(ManagerError):
    """Requested model id is not an enabled registry entry."""


class QueueFullError(ManagerError):
    """The bounded transition FIFO is full."""


class QueueTimeoutError(ManagerError):
    """The request waited longer than its queue timeout for a lease."""


class AcquireCancelledError(ManagerError):
    """The request was cancelled before it received a lease."""


class ShuttingDownError(ManagerError):
    """The supervisor is shutting down and rejects new work."""


class ModelLoadError(ManagerError):
    """A backend failed to preflight, load or become ready."""


class BackendLoadError(ManagerError):
    """Raised by a BackendHandle when readiness fails, times out or stops."""


class BackendCloseError(ManagerError):
    """Raised by a BackendHandle when stopping/reaping fails."""


class BackendHandle:
    """Minimal contract between the supervisor and a model backend.

    The S3 process launcher implements this around a child process
    (for example ``coli serve``) on a private loopback port. Implementations
    must be safe to call from the supervisor worker thread while request
    threads only wait on the supervisor condition.

    Attributes:
        model_id: Registry id served by this backend.

    Methods:
        wait_ready(timeout, should_stop): Block until the backend is ready to
            serve. Must raise BackendLoadError (or another exception) on
            failure, after ``timeout`` seconds, or promptly when
            ``should_stop()`` returns True. Must return only after the model
            is actually usable, not merely after the process was spawned.
        main_exited(): Return True once the main child process has exited,
            even if a descendant (for example a native engine) is still alive.
            The supervisor uses this to trigger crash recovery; is_alive()
            remains the close-time proof that the whole group/job is reaped.
        is_alive(): Return True while the child process (or any descendant
            during close verification) has not been confirmed gone.
        is_busy(): Return True while the backend still has active or queued
            inference turns (including turns whose HTTP client disconnected).
            Must not mutate idle bookkeeping; it is a probe.
        close(): Request stop and reap the backend. Must return only after the
            process is confirmed gone, raising BackendCloseError if it could
            not be reaped. The supervisor verifies is_alive() after close and
            refuses to start a new backend while the old one is alive.
    """

    model_id = ""

    def wait_ready(self, timeout, should_stop):
        raise NotImplementedError

    def main_exited(self):
        raise NotImplementedError

    def is_alive(self):
        raise NotImplementedError

    def is_busy(self):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError


class Lease:
    """A request's hold on the resident model, valid for the whole response."""

    def __init__(self, supervisor, model_id):
        self.model_id = model_id
        self._supervisor = supervisor
        self._released = False

    def release(self):
        if not self._released:
            self._released = True
            self._supervisor._release_lease(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


class _Waiter:
    __slots__ = ("model_id", "deadline", "cancel_event", "result", "withdrawn",
                 "committed")

    def __init__(self, model_id, deadline, cancel_event):
        self.model_id = model_id
        self.deadline = deadline
        self.cancel_event = cancel_event
        self.result = None
        self.withdrawn = False
        self.committed = False


class ModelSupervisor:
    """Single-resident-model supervisor with leases and coalesced switches."""

    def __init__(self, registry, backend_factory, preflight=None,
                 clock=time.monotonic, idle_timeout=600.0, max_queue=8,
                 queue_timeout=300.0, load_timeout=900.0, drain_timeout=45.0,
                 poll_interval=0.05, log=None):
        if registry is None:
            raise ValueError("registry is required")
        if backend_factory is None:
            raise ValueError("backend_factory is required")
        if max_queue < 1:
            raise ValueError("max_queue must be at least 1")
        self._registry = registry
        self._backend_factory = backend_factory
        self._preflight = preflight
        self._clock = clock
        self._idle_timeout = float(idle_timeout) if idle_timeout else 0.0
        self._max_queue = int(max_queue)
        self._queue_timeout = float(queue_timeout)
        self._load_timeout = float(load_timeout)
        self._drain_timeout = float(drain_timeout)
        self._poll_interval = float(poll_interval)
        if self._poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self._log = log

        self._cond = threading.Condition()
        self._state = EMPTY
        self._active_model = None
        self._backend = None
        self._leases = 0
        self._last_used = self._clock()
        self._last_error = None
        self._transition_target = None
        self._queue = deque()
        self._shutdown_requested = False
        self._shutdown_done = False
        self._worker = threading.Thread(
            target=self._run, name="model-supervisor", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------
    # Public status API (read-only snapshots, never touch idle bookkeeping)
    # ------------------------------------------------------------------

    @property
    def state(self):
        with self._cond:
            return self._state

    @property
    def active_model(self):
        with self._cond:
            return self._active_model

    @property
    def last_error(self):
        with self._cond:
            return self._last_error

    @property
    def active_leases(self):
        with self._cond:
            return self._leases

    @property
    def queued_requests(self):
        with self._cond:
            return len(self._queue)

    def status(self):
        with self._cond:
            return {
                "state": self._state,
                "resident": self._active_model,
                "active_leases": self._leases,
                "queued": len(self._queue),
                "last_error": self._last_error,
            }

    def backend_for(self, model_id):
        """Return the resident BackendHandle for model_id, or None.

        Safe public accessor for the HTTP edge. A lease holder may still be
        streaming the old model after a switch has entered DRAINING, so that
        state keeps the handle visible until its last lease is released.
        """
        with self._cond:
            if (self._active_model != model_id or self._backend is None
                    or self._state not in (READY, DRAINING)):
                return None
            return self._backend

    # ------------------------------------------------------------------
    # Request leasing
    # ------------------------------------------------------------------

    def acquire(self, model_id, timeout=None, cancel_event=None):
        """Return a Lease for model_id, waiting through any transition.

        Raises ModelNotFoundError, QueueFullError, QueueTimeoutError,
        AcquireCancelledError, ShuttingDownError or ModelLoadError.
        """
        spec = self._registry.get(model_id)
        if spec is None:
            raise ModelNotFoundError(f"unknown model {model_id!r}")
        if timeout is None:
            timeout = self._queue_timeout
        with self._cond:
            if self._shutdown_requested:
                raise ShuttingDownError("model manager is shutting down")
            self._purge_withdrawn_locked()
            if (self._state == READY and self._active_model == model_id
                    and not self._queue):
                self._leases += 1
                return Lease(self, model_id)
            if len(self._queue) >= self._max_queue:
                raise QueueFullError(
                    f"transition queue is full ({self._max_queue} requests)")
            waiter = _Waiter(model_id, self._clock() + float(timeout),
                             cancel_event)
            if (self._state in (LOADING, DRAINING, STOPPING)
                    and self._transition_target == model_id):
                # Joining an already committed transition generation.
                waiter.committed = True
            self._queue.append(waiter)
            self._cond.notify_all()
            while True:
                if waiter.result is not None:
                    result = waiter.result
                    break
                if self._shutdown_requested:
                    self._withdraw_locked(waiter)
                    raise ShuttingDownError("model manager is shutting down")
                if cancel_event is not None and cancel_event.is_set():
                    self._withdraw_locked(waiter)
                    raise AcquireCancelledError("request cancelled while queued")
                if waiter.committed:
                    wait_for = self._poll_interval
                else:
                    remaining = waiter.deadline - self._clock()
                    if remaining <= 0:
                        self._withdraw_locked(waiter)
                        raise QueueTimeoutError(
                            f"timed out waiting for model {model_id!r}")
                    wait_for = min(self._poll_interval, remaining)
                self._cond.wait(wait_for)
        if isinstance(result, Exception):
            raise result
        lease = result
        # A granted lease belongs to a committed transition; queue_timeout
        # only bounds time spent waiting while queued, never post-commit.
        if (self._shutdown_requested
                or (cancel_event is not None and cancel_event.is_set())):
            lease.release()
            if self._shutdown_requested:
                raise ShuttingDownError("model manager is shutting down")
            raise AcquireCancelledError("request cancelled")
        return lease

    def _release_lease(self, lease):
        with self._cond:
            if self._leases > 0:
                self._leases -= 1
            self._last_used = self._clock()
            if self._log is not None:
                self._log(f"released lease for {lease.model_id}; "
                          f"leases={self._leases}")
            self._cond.notify_all()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self, timeout=None):
        """Stop accepting requests, stop any resident backend and join worker."""
        with self._cond:
            self._shutdown_requested = True
            self._state = SHUTTING_DOWN
            error = ShuttingDownError("model manager is shutting down")
            for waiter in self._queue:
                if waiter.result is None:
                    waiter.result = error
            self._queue.clear()
            self._cond.notify_all()
        worker = self._worker
        if worker is not threading.current_thread():
            worker.join(timeout)
        return not worker.is_alive()

    def wake(self):
        """Nudge the supervisor worker to re-evaluate state and probes."""
        with self._cond:
            self._cond.notify_all()

    # ------------------------------------------------------------------
    # Internal helpers (must be called with the condition held unless noted)
    # ------------------------------------------------------------------

    def _purge_withdrawn_locked(self):
        if not self._queue:
            return
        kept = deque()
        for waiter in self._queue:
            if not waiter.withdrawn:
                kept.append(waiter)
        self._queue = kept

    def _withdraw_locked(self, waiter):
        waiter.withdrawn = True
        if waiter in self._queue:
            self._queue.remove(waiter)
        self._cond.notify_all()

    def _fail_target_locked(self, target, error):
        kept = deque()
        for waiter in self._queue:
            if waiter.model_id == target and waiter.result is None:
                waiter.result = error
            else:
                kept.append(waiter)
        self._queue = kept

    def _mark_committed_locked(self, target):
        for waiter in self._queue:
            if waiter.model_id == target and waiter.result is None:
                waiter.committed = True

    def _grant_ready_locked(self):
        if self._state != READY or self._active_model is None:
            return 0
        granted = 0
        while (self._queue
               and self._queue[0].model_id == self._active_model):
            waiter = self._queue.popleft()
            if waiter.withdrawn or waiter.result is not None:
                continue
            self._leases += 1
            waiter.result = Lease(self, self._active_model)
            granted += 1
        return granted

    def _is_shutting_down(self):
        return self._shutdown_requested

    def _backend_main_exited(self, backend):
        probe = getattr(backend, "main_exited", None)
        if callable(probe):
            try:
                return bool(probe())
            except Exception:  # noqa: BLE001 - unknown liveness fails dead
                return True
        try:
            return not bool(backend.is_alive())
        except Exception:  # noqa: BLE001
            return True

    def _run_preflight(self, spec):
        if self._preflight is not None:
            self._preflight(spec)

    def _close_and_verify(self, handle):
        """Close handle and confirm reaped. Returns (reaped, error_string)."""
        error = None
        try:
            handle.close()
        except Exception as exc:  # noqa: BLE001 - backend-reported failure
            error = f"backend close failed: {exc}"
        try:
            alive = bool(handle.is_alive())
        except Exception as exc:  # noqa: BLE001 - treat unknown as alive
            alive = True
            if error is None:
                error = f"backend liveness probe failed: {exc}"
        if alive:
            if error is None:
                error = "backend still alive after close"
            return False, error
        return True, None

    def _reap_loop(self, handle):
        """Close handle until confirmed reaped; False if shutdown interrupted."""
        while True:
            reaped, error = self._close_and_verify(handle)
            if reaped:
                return True
            with self._cond:
                self._last_error = error
                if self._shutdown_requested:
                    return False
                self._cond.wait(self._poll_interval)

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    def _run(self):
        try:
            while True:
                task = self._next_task()
                if task is None:
                    break
                kind = task[0]
                if kind == "load":
                    self._do_load(task[1], task[2])
                elif kind == "switch":
                    self._do_switch(task[1], task[2])
                elif kind == "unload":
                    self._do_unload(task[1])
                elif kind == "reap_dead":
                    self._do_reap_dead(task[1], task[2])
        except Exception as exc:  # noqa: BLE001 - fail closed, never hang waiters
            with self._cond:
                self._shutdown_requested = True
                self._state = SHUTTING_DOWN
                self._last_error = f"supervisor worker error: {exc}"
                err = ManagerError(self._last_error)
                for waiter in self._queue:
                    if waiter.result is None:
                        waiter.result = err
                self._queue.clear()
                self._cond.notify_all()
        finally:
            self._cleanup_on_shutdown()

    def _next_task(self):
        """Decide the next blocking task; returns None when shutting down."""
        while True:
            ready_backend = None
            with self._cond:
                if self._shutdown_requested:
                    return None
                self._purge_withdrawn_locked()
                if self._state == READY and self._backend is not None:
                    ready_backend = self._backend
            if ready_backend is not None:
                main_gone = self._backend_main_exited(ready_backend)
                with self._cond:
                    if self._shutdown_requested:
                        return None
                    if (self._state != READY
                            or self._backend is not ready_backend):
                        continue
                    if main_gone:
                        model_id = self._active_model
                        self._state = STOPPING
                        self._active_model = None
                        self._transition_target = None
                        self._cond.notify_all()
                        return ("reap_dead", ready_backend, model_id)

            preflight_kind = None
            preflight_spec = None
            target = None
            idle_backend = None
            with self._cond:
                if self._shutdown_requested:
                    return None
                self._purge_withdrawn_locked()
                if self._state == READY:
                    if self._grant_ready_locked():
                        self._cond.notify_all()
                    if self._queue:
                        target = self._queue[0].model_id
                        if target == self._active_model:
                            continue
                        spec = self._registry.get(target)
                        if spec is None:
                            self._fail_target_locked(
                                target,
                                ModelNotFoundError(f"unknown model {target!r}"))
                            self._cond.notify_all()
                            continue
                        preflight_kind = "switch"
                        preflight_spec = spec
                    else:
                        if (self._idle_timeout <= 0 or self._leases > 0
                                or self._backend is None):
                            self._cond.wait(self._poll_interval)
                            continue
                        due_in = (self._last_used + self._idle_timeout
                                  - self._clock())
                        if due_in > 0:
                            self._cond.wait(
                                min(self._poll_interval, due_in))
                            continue
                        preflight_kind = "idle"
                        idle_backend = self._backend
                elif self._state == EMPTY:
                    if not self._queue:
                        self._cond.wait(self._poll_interval)
                        continue
                    target = self._queue[0].model_id
                    spec = self._registry.get(target)
                    if spec is None:
                        self._fail_target_locked(
                            target,
                            ModelNotFoundError(f"unknown model {target!r}"))
                        self._cond.notify_all()
                        continue
                    preflight_kind = "load"
                    preflight_spec = spec
                else:
                    # Blocking phases run inside their task methods; wait here
                    # if a future state ever lands back in the loop.
                    self._cond.wait(self._poll_interval)
                    continue

            if preflight_kind == "idle":
                try:
                    busy = bool(idle_backend.is_busy())
                except Exception:  # noqa: BLE001 - unknown means still busy
                    busy = True
                with self._cond:
                    if self._shutdown_requested:
                        return None
                    if busy:
                        if (self._state == READY and self._leases == 0
                                and not self._queue):
                            # Cancelled turns still draining extend idle time.
                            self._last_used = self._clock()
                        continue
                    if (self._state != READY or self._leases > 0
                            or self._queue
                            or (self._last_used + self._idle_timeout)
                            > self._clock()):
                        continue
                    self._state = UNLOADING
                    self._active_model = None
                    self._cond.notify_all()
                    return ("unload", idle_backend)

            try:
                self._run_preflight(preflight_spec)
            except Exception as exc:  # noqa: BLE001 - surface to waiters
                message = f"preflight failed for {target!r}: {exc}"
                with self._cond:
                    if self._shutdown_requested:
                        return None
                    self._last_error = message
                    self._fail_target_locked(target, ModelLoadError(message))
                    self._cond.notify_all()
                continue

            with self._cond:
                if self._shutdown_requested:
                    return None
                self._purge_withdrawn_locked()
                if not self._queue or self._queue[0].model_id != target:
                    continue
                if preflight_kind == "switch":
                    if self._state != READY:
                        continue
                    self._state = DRAINING
                    self._transition_target = target
                    self._mark_committed_locked(target)
                    self._cond.notify_all()
                    return ("switch", target, preflight_spec)
                if self._state != EMPTY:
                    continue
                self._state = LOADING
                self._transition_target = target
                self._mark_committed_locked(target)
                self._cond.notify_all()
                return ("load", target, preflight_spec)

    def _do_load(self, target, spec):
        handle = None
        try:
            handle = self._backend_factory(spec)
            if handle is None:
                raise ModelLoadError(
                    f"backend factory returned no handle for {target!r}")
            handle.wait_ready(self._load_timeout,
                              lambda: self._shutdown_requested)
        except Exception as exc:  # noqa: BLE001 - normalize backend failure
            if isinstance(exc, ModelLoadError):
                error = exc
            else:
                error = ModelLoadError(
                    f"failed to load model {target!r}: {exc}")
                error.__cause__ = exc
            unreaped = False
            if handle is not None:
                reaped, close_error = self._close_and_verify(handle)
                if not reaped:
                    unreaped = True
                    error = ModelLoadError(f"{error}; {close_error}")
            with self._cond:
                if self._shutdown_requested:
                    self._last_error = str(error)
                    return
                self._last_error = str(error)
                self._transition_target = None
                self._fail_target_locked(target, error)
                if unreaped:
                    # Never allow another backend to start over a live child.
                    self._state = STOPPING
                    self._cond.notify_all()
                else:
                    self._state = EMPTY
                    self._cond.notify_all()
                    return
            if not self._reap_loop(handle):
                return
            with self._cond:
                if self._shutdown_requested:
                    return
                self._state = EMPTY
                self._cond.notify_all()
            return

        with self._cond:
            if self._shutdown_requested:
                to_close = handle
            else:
                self._backend = handle
                self._active_model = target
                self._state = READY
                self._transition_target = None
                self._last_error = None
                self._last_used = self._clock()
                self._grant_ready_locked()
                self._cond.notify_all()
                to_close = None
        if to_close is not None:
            reaped, error = self._close_and_verify(to_close)
            if not reaped:
                with self._cond:
                    self._last_error = error

    def _do_switch(self, target, spec):
        old_backend = self._backend
        drain_deadline = None
        while True:
            with self._cond:
                if self._shutdown_requested:
                    return
                if self._leases > 0:
                    # Never interrupt a connected stream; reset drain bound.
                    drain_deadline = None
                    self._cond.wait(self._poll_interval)
                    continue
                if drain_deadline is None:
                    drain_deadline = self._clock() + self._drain_timeout
            if self._backend_main_exited(old_backend):
                # The old main process crashed mid-switch (even if a
                # descendant lingers): reap immediately instead of waiting
                # out the drain bound on a fail-busy probe.
                break
            try:
                busy = bool(old_backend.is_busy())
            except Exception:  # noqa: BLE001 - unknown means still busy
                busy = True
            if not busy:
                break
            with self._cond:
                if self._shutdown_requested:
                    return
                if self._leases > 0:
                    drain_deadline = None
                    continue
                remaining = drain_deadline - self._clock()
                if remaining <= 0:
                    # Bound elapsed for disconnected turns: hard-stop below.
                    break
                self._cond.wait(min(self._poll_interval, remaining))

        with self._cond:
            if self._shutdown_requested:
                return
            self._state = STOPPING
            self._active_model = None
            self._cond.notify_all()
        if not self._reap_loop(old_backend):
            return
        with self._cond:
            if self._shutdown_requested:
                return
            self._backend = None
            self._active_model = None
            self._state = EMPTY
            self._transition_target = None
            self._cond.notify_all()

    def _do_reap_dead(self, backend, model_id):
        reaped = self._reap_loop(backend)
        if not reaped:
            return
        with self._cond:
            if self._shutdown_requested:
                return
            self._backend = None
            self._active_model = None
            self._transition_target = None
            self._last_error = (
                f"resident backend for {model_id!r} exited unexpectedly")
            self._state = EMPTY
            self._cond.notify_all()

    def _do_unload(self, backend):
        reaped = self._reap_loop(backend)
        with self._cond:
            if reaped:
                self._backend = None
            if not reaped or self._shutdown_requested:
                return
            self._state = EMPTY
            self._last_error = None
            self._cond.notify_all()

    def _cleanup_on_shutdown(self):
        with self._cond:
            backend = self._backend
            self._backend = None
            self._active_model = None
            self._transition_target = None
        if backend is not None:
            reaped, error = self._close_and_verify(backend)
            if not reaped:
                with self._cond:
                    self._last_error = error
        with self._cond:
            self._shutdown_done = True
            self._cond.notify_all()
