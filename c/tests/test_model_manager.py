"""CPU-only tests for the model supervisor core (model_manager.py).

Uses a fake clock, fake backend handles and a fake backend factory. It never
launches real models, accesses Ollama, or touches the GPU.
"""

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_manager import (
    AcquireCancelledError,
    BackendHandle,
    BackendLoadError,
    DRAINING,
    EMPTY,
    LOADING,
    ModelLoadError,
    ModelNotFoundError,
    ModelSupervisor,
    QueueFullError,
    QueueTimeoutError,
    READY,
    ShuttingDownError,
    STOPPING,
    UNLOADING,
)
from model_registry import ModelRegistry, ModelSpec


class FakeClock:
    def __init__(self, start=1000.0):
        self._lock = threading.Lock()
        self._now = float(start)

    def __call__(self):
        with self._lock:
            return self._now

    def advance(self, delta):
        with self._lock:
            self._now += float(delta)


class FakeBackend(BackendHandle):
    def __init__(self, model_id, events, wait_gate=None, wait_error=None,
                 busy=False, allow_reap=True):
        self.model_id = model_id
        self.events = events
        self.wait_gate = wait_gate
        self.wait_error = wait_error
        self.busy = busy
        self.alive = True
        self.main_dead = False
        self.allow_reap = allow_reap
        self.close_calls = 0
        self.is_busy_calls = 0
        self.is_alive_calls = 0
        self.main_exited_calls = 0
        self.ready_started = threading.Event()
        self.close_event = threading.Event()
        self.events.append(("create", model_id))

    def wait_ready(self, timeout, should_stop):
        self.events.append(("wait_ready", self.model_id))
        self.ready_started.set()
        if self.wait_gate is not None:
            while not self.wait_gate.wait(0.005):
                if should_stop():
                    self.events.append(("load_stopped", self.model_id))
                    raise BackendLoadError(
                        f"load of {self.model_id!r} stopped by shutdown")
        if should_stop():
            self.events.append(("load_stopped", self.model_id))
            raise BackendLoadError(
                f"load of {self.model_id!r} stopped by shutdown")
        if self.wait_error is not None:
            self.events.append(("load_failed", self.model_id))
            raise self.wait_error
        self.events.append(("ready", self.model_id))

    def main_exited(self):
        self.main_exited_calls += 1
        return self.main_dead or not self.alive

    def is_alive(self):
        self.is_alive_calls += 1
        return self.alive

    def is_busy(self):
        self.is_busy_calls += 1
        return self.busy

    def close(self):
        self.close_calls += 1
        self.events.append(("close", self.model_id))
        self.close_event.set()
        if self.allow_reap:
            self.alive = False
            self.events.append(("reaped", self.model_id))


class FakeFactory:
    """Creates FakeBackend objects; behavior per model can be a dict or list."""

    def __init__(self, events):
        self.events = events
        self.behaviors = {}
        self.created = []

    def __call__(self, spec):
        self.events.append(("factory", spec.id))
        behavior = self.behaviors.get(spec.id, {})
        if isinstance(behavior, list):
            if len(behavior) > 1:
                behavior = behavior.pop(0)
            else:
                behavior = behavior[0] if behavior else {}
        error = behavior.get("factory_error")
        if error is not None:
            raise error
        kwargs = {k: v for k, v in behavior.items() if k != "factory_error"}
        backend = FakeBackend(spec.id, self.events, **kwargs)
        self.created.append(backend)
        return backend

    def created_ids(self):
        return [b.model_id for b in self.created]

    def by_model(self, model_id):
        matches = [b for b in self.created if b.model_id == model_id]
        return matches


def make_registry(*model_ids):
    entries = [
        ModelSpec(
            id=model_id,
            path=f"/fake/models/{model_id}",
            enabled=True,
            context=8192,
            max_context=262144,
            family_id="qwen36",
        )
        for model_id in model_ids
    ]
    return ModelRegistry(entries=entries, roots=("/fake/models",))


def wait_until(predicate, timeout=3.0, message="condition not reached"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.002)
    raise AssertionError(message)


class SupervisorTestBase(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.events = []
        self.factory = FakeFactory(self.events)
        self.registry = make_registry("model-a", "model-b", "model-c")
        self._supervisors = []

    def tearDown(self):
        for sup in self._supervisors:
            try:
                sup.shutdown(2.0)
            except Exception:
                pass

    def make_supervisor(self, **kwargs):
        options = dict(
            clock=self.clock,
            idle_timeout=10.0,
            max_queue=4,
            queue_timeout=5.0,
            load_timeout=30.0,
            drain_timeout=5.0,
            poll_interval=0.005,
        )
        options.update(kwargs)
        sup = ModelSupervisor(self.registry, self.factory, **options)
        self._supervisors.append(sup)
        return sup

    def run_acquire(self, sup, model_id, **kwargs):
        outcome = {}

        def target():
            try:
                outcome["lease"] = sup.acquire(model_id, **kwargs)
            except Exception as exc:  # noqa: BLE001 - test records it
                outcome["error"] = exc

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        return thread, outcome

    def wait_thread(self, thread, timeout=3.0):
        thread.join(timeout)
        self.assertFalse(thread.is_alive(), "acquire thread did not finish")

    def load_and_keep_lease(self, sup, model_id):
        lease = sup.acquire(model_id)
        wait_until(lambda: sup.state == READY and sup.active_model == model_id)
        return lease


class SingleAndConcurrentLoadTest(SupervisorTestBase):
    def test_single_load_and_release(self):
        sup = self.make_supervisor()
        self.assertEqual(sup.state, EMPTY)
        lease = sup.acquire("model-a")
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")
        self.assertEqual(sup.active_leases, 1)
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        backend = self.factory.created[0]
        self.assertTrue(backend.alive)

        lease.release()
        self.assertEqual(sup.active_leases, 0)
        self.assertEqual(sup.state, READY)

        with sup.acquire("model-a") as second:
            self.assertEqual(second.model_id, "model-a")
            self.assertEqual(sup.active_leases, 1)
            self.assertEqual(len(self.factory.created), 1)
        self.assertEqual(sup.active_leases, 0)

    def test_unknown_model_raises_without_starting_backend(self):
        sup = self.make_supervisor()
        with self.assertRaises(ModelNotFoundError):
            sup.acquire("missing")
        self.assertEqual(self.factory.created, [])
        self.assertEqual(sup.state, EMPTY)

    def test_duplicate_startup_coalesces_onto_one_load(self):
        sup = self.make_supervisor(max_queue=4)
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.factory.behaviors["model-a"] = {"wait_gate": gate}

        threads = []
        outcomes = []
        for _ in range(3):
            thread, outcome = self.run_acquire(sup, "model-a")
            threads.append(thread)
            outcomes.append(outcome)

        wait_until(lambda: sup.state == LOADING, message="not loading")
        wait_until(lambda: sup.queued_requests == 3,
                   message="waiters not queued")
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        self.assertEqual(len(self.factory.by_model("model-a")), 1)
        gate.set()
        for thread in threads:
            self.wait_thread(thread)
        leases = []
        for outcome in outcomes:
            self.assertNotIn("error", outcome)
            leases.append(outcome["lease"])
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")
        self.assertEqual(sup.active_leases, 3)
        self.assertEqual(len(self.factory.by_model("model-a")), 1)
        for lease in leases:
            lease.release()
        self.assertEqual(sup.active_leases, 0)

    def test_same_model_leases_are_steady_state(self):
        sup = self.make_supervisor()
        first = sup.acquire("model-a")
        second = sup.acquire("model-a")
        third = sup.acquire("model-a")
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_leases, 3)
        self.assertEqual(len(self.factory.created), 1)
        self.assertEqual(sup.queued_requests, 0)
        first.release()
        self.assertEqual(sup.active_leases, 2)
        self.assertEqual(sup.state, READY)
        second.release()
        third.release()
        self.assertEqual(sup.active_leases, 0)
        self.assertEqual(sup.state, READY)


class SwitchAndDrainTest(SupervisorTestBase):
    def test_switch_waits_for_active_stream_and_serializes_close(self):
        sup = self.make_supervisor()
        lease_a = self.load_and_keep_lease(sup, "model-a")
        backend_a = self.factory.created[0]

        thread_b, outcome_b = self.run_acquire(sup, "model-b")
        wait_until(lambda: sup.state == DRAINING,
                   message="switch did not enter DRAINING")
        self.assertEqual(sup.active_model, "model-a")
        self.assertEqual(backend_a.close_calls, 0)
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        self.assertNotIn("lease", outcome_b)
        thread_b.is_alive()

        lease_a.release()
        self.wait_thread(thread_b)
        self.assertNotIn("error", outcome_b)
        lease_b = outcome_b["lease"]
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-b")
        self.assertEqual(backend_a.close_calls, 1)
        self.assertFalse(backend_a.alive)
        self.assertEqual(self.factory.created_ids(), ["model-a", "model-b"])

        reaped_a = self.events.index(("reaped", "model-a"))
        factory_b = self.events.index(("factory", "model-b"))
        self.assertLess(reaped_a, factory_b,
                        "new backend started before old child was reaped")
        lease_b.release()

    def test_disconnect_drain_waits_for_backend_busy_probe(self):
        sup = self.make_supervisor()
        lease_a = self.load_and_keep_lease(sup, "model-a")
        backend_a = self.factory.created[0]

        thread_b, outcome_b = self.run_acquire(sup, "model-b")
        wait_until(lambda: sup.state == DRAINING)
        backend_a.busy = True
        lease_a.release()
        wait_until(lambda: backend_a.is_busy_calls >= 1,
                   message="busy probe was not called")
        time.sleep(0.05)
        self.assertEqual(sup.state, DRAINING)
        self.assertEqual(backend_a.close_calls, 0)
        self.assertEqual(self.factory.created_ids(), ["model-a"])

        backend_a.busy = False
        self.wait_thread(thread_b)
        self.assertNotIn("error", outcome_b)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-b")
        self.assertFalse(backend_a.alive)
        outcome_b["lease"].release()

    def test_drain_timeout_hard_stops_disconnected_turn(self):
        sup = self.make_supervisor(drain_timeout=5.0, queue_timeout=60.0)
        lease_a = self.load_and_keep_lease(sup, "model-a")
        backend_a = self.factory.created[0]
        backend_a.busy = True

        thread_b, outcome_b = self.run_acquire(sup, "model-b")
        wait_until(lambda: sup.state == DRAINING)
        lease_a.release()
        wait_until(lambda: backend_a.is_busy_calls >= 1
                   and sup.active_leases == 0)
        time.sleep(0.02)
        self.assertEqual(backend_a.close_calls, 0)
        self.clock.advance(5.5)
        self.wait_thread(thread_b)
        self.assertNotIn("error", outcome_b)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-b")
        self.assertEqual(backend_a.close_calls, 1)
        self.assertFalse(backend_a.alive)
        outcome_b["lease"].release()


class QueueSemanticsTest(SupervisorTestBase):
    def setUp(self):
        super().setUp()
        self.gate = threading.Event()
        self.addCleanup(self.gate.set)

    def _blocked_load(self, sup, model_id="model-a"):
        self.factory.behaviors[model_id] = {"wait_gate": self.gate}
        thread, outcome = self.run_acquire(sup, model_id)
        wait_until(lambda: sup.state == LOADING)
        wait_until(lambda: sup.queued_requests == 1)
        return thread, outcome

    def test_queue_full_rejects_extra_request(self):
        sup = self.make_supervisor(max_queue=1)
        thread_a, outcome_a = self._blocked_load(sup)
        with self.assertRaises(QueueFullError):
            sup.acquire("model-b")
        self.assertEqual(sup.queued_requests, 1)
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        self.gate.set()
        self.wait_thread(thread_a)
        self.assertNotIn("error", outcome_a)
        outcome_a["lease"].release()

    def test_queue_timeout_withdraws_before_grant(self):
        sup = self.make_supervisor(max_queue=2)
        thread_a, outcome_a = self._blocked_load(sup)
        thread_b, outcome_b = self.run_acquire(sup, "model-b", timeout=1.0)
        wait_until(lambda: sup.queued_requests == 2)
        self.clock.advance(1.5)
        self.wait_thread(thread_b)
        self.assertIsInstance(outcome_b.get("error"), QueueTimeoutError)
        wait_until(lambda: sup.queued_requests == 1)
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        self.gate.set()
        self.wait_thread(thread_a)
        self.assertNotIn("error", outcome_a)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")
        outcome_a["lease"].release()

    def test_queue_cancel_withdraws_before_grant(self):
        sup = self.make_supervisor(max_queue=2)
        thread_a, outcome_a = self._blocked_load(sup)
        cancel = threading.Event()
        thread_b, outcome_b = self.run_acquire(
            sup, "model-b", cancel_event=cancel)
        wait_until(lambda: sup.queued_requests == 2)
        cancel.set()
        self.wait_thread(thread_b)
        self.assertIsInstance(outcome_b.get("error"), AcquireCancelledError)
        wait_until(lambda: sup.queued_requests == 1)
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        self.gate.set()
        self.wait_thread(thread_a)
        self.assertNotIn("error", outcome_a)
        outcome_a["lease"].release()

    def test_pre_commit_switch_cancel_leaves_old_ready(self):
        preflight_enter = threading.Event()
        preflight_release = threading.Event()
        self.addCleanup(preflight_release.set)
        preflight_done = threading.Event()

        def preflight(spec):
            if spec.id == "model-b":
                preflight_enter.set()
                preflight_release.wait(3.0)
                preflight_done.set()

        sup = self.make_supervisor(preflight=preflight)
        lease_a = sup.acquire("model-a")
        self.assertEqual(sup.state, READY)
        cancel = threading.Event()
        thread_b, outcome_b = self.run_acquire(
            sup, "model-b", cancel_event=cancel)
        self.assertTrue(preflight_enter.wait(3.0))
        self.assertEqual(sup.state, READY)
        cancel.set()
        self.wait_thread(thread_b)
        self.assertIsInstance(outcome_b.get("error"), AcquireCancelledError)
        preflight_release.set()
        self.assertTrue(preflight_done.wait(3.0))
        sup.wake()
        time.sleep(0.03)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        lease_a.release()
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")

    def test_queue_timeout_does_not_reject_lease_after_committed_load(self):
        sup = self.make_supervisor(max_queue=4, queue_timeout=5.0)
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.factory.behaviors["model-a"] = {"wait_gate": gate}
        thread1, outcome1 = self.run_acquire(sup, "model-a", timeout=5.0)
        wait_until(lambda: sup.state == LOADING)
        wait_until(lambda: sup.queued_requests == 1)
        self.clock.advance(10.0)
        thread2, outcome2 = self.run_acquire(sup, "model-a", timeout=5.0)
        wait_until(lambda: sup.queued_requests == 2)
        self.clock.advance(10.0)
        time.sleep(0.03)
        self.assertTrue(thread1.is_alive())
        self.assertTrue(thread2.is_alive())
        gate.set()
        self.wait_thread(thread1)
        self.wait_thread(thread2)
        for outcome in (outcome1, outcome2):
            self.assertNotIn("error", outcome)
            self.assertEqual(outcome["lease"].model_id, "model-a")
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_leases, 2)
        outcome1["lease"].release()
        outcome2["lease"].release()
        self.assertEqual(sup.active_leases, 0)

    def test_committed_load_finishes_after_initiator_cancel(self):
        sup = self.make_supervisor(max_queue=2)
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.factory.behaviors["model-a"] = {"wait_gate": gate}
        cancel = threading.Event()
        thread, outcome = self.run_acquire(
            sup, "model-a", cancel_event=cancel)
        wait_until(lambda: sup.state == LOADING)
        wait_until(lambda: sup.queued_requests == 1)
        # Cancel only after the transition has committed to LOADING.
        cancel.set()
        self.wait_thread(thread)
        self.assertIsInstance(outcome.get("error"), AcquireCancelledError)
        wait_until(lambda: sup.queued_requests == 0)
        gate.set()
        wait_until(lambda: sup.state == READY
                   and sup.active_model == "model-a")
        self.assertEqual(sup.active_leases, 0)
        self.assertEqual(len(self.factory.by_model("model-a")), 1)
        self.assertTrue(self.factory.created[0].alive)


class FailureAndRetryTest(SupervisorTestBase):
    def test_failed_load_returns_empty_and_retry_succeeds(self):
        sup = self.make_supervisor()
        self.factory.behaviors["model-a"] = [
            {"wait_error": BackendLoadError("boom")},
            {},
        ]
        with self.assertRaises(ModelLoadError) as ctx:
            sup.acquire("model-a")
        self.assertIn("boom", str(ctx.exception))
        self.assertEqual(sup.state, EMPTY)
        self.assertIsNone(sup.active_model)
        self.assertIn("boom", sup.last_error or "")
        self.assertEqual(sup.active_leases, 0)
        first = self.factory.created[0]
        self.assertEqual(first.close_calls, 1)
        self.assertFalse(first.alive)

        with sup.acquire("model-a") as lease:
            self.assertEqual(sup.state, READY)
            self.assertEqual(sup.active_model, "model-a")
            self.assertIsNone(sup.last_error)
            self.assertEqual(lease.model_id, "model-a")
        self.assertEqual(len(self.factory.by_model("model-a")), 2)

    def test_preflight_failure_preserves_old_ready(self):
        fail_b = {"value": True}

        def preflight(spec):
            if spec.id == "model-b" and fail_b["value"]:
                raise RuntimeError("model files incomplete")

        sup = self.make_supervisor(preflight=preflight)
        lease_a = sup.acquire("model-a")
        old = self.factory.created[0]
        with self.assertRaises(ModelLoadError) as ctx:
            sup.acquire("model-b")
        self.assertIn("preflight", str(ctx.exception))
        self.assertIn("incomplete", str(ctx.exception))
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")
        self.assertEqual(sup.active_leases, 1)
        self.assertEqual(old.close_calls, 0)
        self.assertTrue(old.alive)
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        self.assertIn("incomplete", sup.last_error or "")
        lease_a.release()
        # Old model is still fully usable.
        with sup.acquire("model-a") as again:
            self.assertEqual(again.model_id, "model-a")
        self.assertEqual(old.close_calls, 0)

    def test_failed_target_after_old_stops_returns_empty(self):
        sup = self.make_supervisor()
        lease_a = sup.acquire("model-a")
        old = self.factory.created[0]
        self.factory.behaviors["model-b"] = {
            "wait_error": BackendLoadError("target exploded")}
        lease_a.release()
        with self.assertRaises(ModelLoadError) as ctx:
            sup.acquire("model-b")
        self.assertIn("target exploded", str(ctx.exception))
        self.assertEqual(sup.state, EMPTY)
        self.assertIsNone(sup.active_model)
        self.assertIn("target exploded", sup.last_error or "")
        self.assertEqual(old.close_calls, 1)
        self.assertFalse(old.alive)
        failed_b = self.factory.by_model("model-b")[0]
        self.assertEqual(failed_b.close_calls, 1)
        self.assertFalse(failed_b.alive)
        # No automatic restart of the previous model.
        self.assertEqual(self.factory.created_ids(), ["model-a", "model-b"])
        self.assertEqual(sup.active_leases, 0)
        # Subsequent request loads on demand.
        with sup.acquire("model-a") as lease:
            self.assertEqual(sup.active_model, "model-a")
            self.assertEqual(lease.model_id, "model-a")
        self.assertEqual(self.factory.created_ids(),
                         ["model-a", "model-b", "model-a"])

    def test_unreaped_old_child_blocks_new_target(self):
        sup = self.make_supervisor()
        lease_a = sup.acquire("model-a")
        old = self.factory.created[0]
        old.allow_reap = False
        lease_a.release()

        thread_b, outcome_b = self.run_acquire(sup, "model-b")
        wait_until(lambda: sup.state == STOPPING,
                   message="did not enter STOPPING")
        wait_until(lambda: old.close_calls >= 2,
                   message="supervisor did not retry close")
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        self.assertTrue(old.alive)
        self.assertNotIn("lease", outcome_b)
        self.assertIsNone(sup.active_model)
        self.assertIn("still alive", sup.last_error or "")

        old.allow_reap = True
        self.wait_thread(thread_b)
        self.assertNotIn("error", outcome_b)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-b")
        self.assertFalse(old.alive)
        reaped_a = self.events.index(("reaped", "model-a"))
        factory_b = self.events.index(("factory", "model-b"))
        self.assertLess(reaped_a, factory_b)
        outcome_b["lease"].release()


class CrashRecoveryTest(SupervisorTestBase):
    def test_dead_resident_backend_reaped_then_retry_loads(self):
        sup = self.make_supervisor(idle_timeout=0.0)
        lease = sup.acquire("model-a")
        first = self.factory.created[0]
        lease.release()
        first.alive = False
        wait_until(lambda: sup.state == EMPTY, timeout=2.0,
                   message="dead resident backend was not reaped")
        self.assertIsNone(sup.active_model)
        self.assertIn("model-a", sup.last_error or "")
        self.assertIn("exited unexpectedly", sup.last_error or "")
        self.assertEqual(first.close_calls, 1)
        self.assertEqual(self.factory.created_ids(), ["model-a"])

        with sup.acquire("model-a") as retry_lease:
            self.assertEqual(sup.state, READY)
            self.assertEqual(sup.active_model, "model-a")
            self.assertEqual(retry_lease.model_id, "model-a")
            self.assertIsNone(sup.last_error)
        self.assertEqual(self.factory.created_ids(), ["model-a", "model-a"])
        self.assertEqual(sup.active_leases, 0)

    def test_main_exited_with_live_descendants_reaped_quickly(self):
        # POSIX-shaped crash: coli serve main exits, native engine lingers so
        # is_alive() is still True until close() reaps the process group.
        sup = self.make_supervisor(drain_timeout=30.0, idle_timeout=0.0)
        lease = sup.acquire("model-a")
        old = self.factory.created[0]
        lease.release()
        old.main_dead = True
        self.assertTrue(old.is_alive())
        self.assertTrue(old.main_exited())
        started = time.monotonic()
        wait_until(lambda: sup.state == EMPTY, timeout=2.0,
                   message="main-exited backend with lingering descendant "
                           "was not reaped")
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(old.close_calls, 1)
        self.assertFalse(old.alive)
        self.assertIn("model-a", sup.last_error or "")
        with sup.acquire("model-a") as retry_lease:
            self.assertEqual(sup.state, READY)
            self.assertEqual(sup.active_model, "model-a")
            self.assertEqual(retry_lease.model_id, "model-a")
        self.assertEqual(self.factory.created_ids(), ["model-a", "model-a"])

    def test_main_dead_with_live_descendant_switch_skips_drain_timeout(self):
        sup = self.make_supervisor(drain_timeout=30.0, queue_timeout=60.0)
        lease_a = sup.acquire("model-a")
        old = self.factory.created[0]
        old.busy = True
        thread_b, outcome_b = self.run_acquire(sup, "model-b")
        wait_until(lambda: sup.state == DRAINING)
        old.main_dead = True
        self.assertTrue(old.is_alive())
        started = time.monotonic()
        lease_a.release()
        self.wait_thread(thread_b, timeout=2.0)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertNotIn("error", outcome_b)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-b")
        self.assertEqual(old.close_calls, 1)
        self.assertFalse(old.alive)
        outcome_b["lease"].release()

    def test_dead_old_backend_during_drain_does_not_wait_timeout(self):
        sup = self.make_supervisor(drain_timeout=30.0, queue_timeout=60.0)
        lease_a = sup.acquire("model-a")
        old = self.factory.created[0]
        old.busy = True
        thread_b, outcome_b = self.run_acquire(sup, "model-b")
        wait_until(lambda: sup.state == DRAINING)
        old.alive = False
        old.busy = True
        started = time.monotonic()
        lease_a.release()
        self.wait_thread(thread_b, timeout=2.0)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertNotIn("error", outcome_b)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-b")
        self.assertEqual(old.close_calls, 1)
        self.assertFalse(old.alive)
        outcome_b["lease"].release()


class IdleUnloadTest(SupervisorTestBase):
    def test_idle_timer_probes_and_busy_drain(self):
        sup = self.make_supervisor(idle_timeout=10.0)
        lease = sup.acquire("model-a")
        backend = self.factory.created[0]
        lease.release()
        self.assertEqual(sup.state, READY)

        # Probing/status reads do not extend the idle timer.
        self.clock.advance(5.0)
        sup.status()
        sup.wake()
        time.sleep(0.03)
        self.assertEqual(sup.state, READY)
        self.assertEqual(backend.close_calls, 0)

        # At the idle deadline the busy probe runs; busy extends last_used.
        backend.busy = True
        self.clock.advance(5.0)
        wait_until(lambda: backend.is_busy_calls >= 1,
                   message="idle busy probe not called")
        time.sleep(0.03)
        self.assertEqual(sup.state, READY)
        self.assertEqual(backend.close_calls, 0)

        # Full idle window since the last busy drain is still required.
        self.clock.advance(5.0)
        time.sleep(0.03)
        self.assertEqual(sup.state, READY)
        backend.busy = False
        self.clock.advance(4.5)
        time.sleep(0.03)
        self.assertEqual(sup.state, READY)
        self.assertEqual(backend.close_calls, 0)

        self.clock.advance(1.0)
        wait_until(lambda: sup.state == EMPTY,
                   message="idle unload did not run")
        self.assertIsNone(sup.active_model)
        self.assertEqual(backend.close_calls, 1)
        self.assertFalse(backend.alive)
        self.assertEqual(sup.active_leases, 0)

    def test_idle_disabled_never_unloads(self):
        sup = self.make_supervisor(idle_timeout=0.0)
        lease = sup.acquire("model-a")
        backend = self.factory.created[0]
        lease.release()
        self.clock.advance(1000000.0)
        sup.wake()
        time.sleep(0.03)
        self.assertEqual(sup.state, READY)
        self.assertEqual(sup.active_model, "model-a")
        self.assertEqual(backend.close_calls, 0)

    def test_inference_release_restarts_idle_timer(self):
        sup = self.make_supervisor(idle_timeout=10.0)
        first = sup.acquire("model-a")
        backend = self.factory.created[0]
        self.clock.advance(9.0)
        first.release()  # real inference completion resets the timer
        self.clock.advance(5.0)
        sup.wake()
        time.sleep(0.03)
        self.assertEqual(sup.state, READY)
        self.assertEqual(backend.close_calls, 0)
        self.clock.advance(5.5)
        wait_until(lambda: sup.state == EMPTY)
        self.assertEqual(backend.close_calls, 1)


class ShutdownTest(SupervisorTestBase):
    def test_shutdown_during_load_closes_handle_and_fails_waiters(self):
        sup = self.make_supervisor(max_queue=2)
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.factory.behaviors["model-a"] = {"wait_gate": gate}
        thread, outcome = self.run_acquire(sup, "model-a")
        wait_until(lambda: sup.state == LOADING)
        wait_until(lambda: sup.queued_requests == 1)
        backend = self.factory.created[0]

        self.assertTrue(sup.shutdown(3.0))
        self.wait_thread(thread)
        self.assertIsInstance(outcome.get("error"), ShuttingDownError)
        self.assertEqual(sup.state, "SHUTTING_DOWN")
        self.assertIsNone(sup.active_model)
        self.assertEqual(backend.close_calls, 1)
        self.assertFalse(backend.alive)
        self.assertEqual(sup.active_leases, 0)
        with self.assertRaises(ShuttingDownError):
            sup.acquire("model-b")

    def test_shutdown_closes_ready_backend(self):
        sup = self.make_supervisor()
        lease = sup.acquire("model-a")
        backend = self.factory.created[0]
        self.assertEqual(sup.state, READY)
        self.assertTrue(sup.shutdown(3.0))
        self.assertEqual(sup.state, "SHUTTING_DOWN")
        self.assertEqual(backend.close_calls, 1)
        self.assertFalse(backend.alive)
        self.assertIsNone(sup.active_model)
        lease.release()  # releasing after shutdown is harmless
        self.assertEqual(sup.active_leases, 0)
        with self.assertRaises(ShuttingDownError):
            sup.acquire("model-a")
        # Repeated shutdown is idempotent.
        self.assertTrue(sup.shutdown(1.0))
        self.assertEqual(backend.close_calls, 1)

    def test_shutdown_during_switch_stops_old_backend(self):
        sup = self.make_supervisor()
        lease_a = sup.acquire("model-a")
        old = self.factory.created[0]
        thread_b, outcome_b = self.run_acquire(sup, "model-b")
        wait_until(lambda: sup.state == DRAINING)
        self.assertTrue(sup.shutdown(3.0))
        self.wait_thread(thread_b)
        self.assertIsInstance(outcome_b.get("error"), ShuttingDownError)
        self.assertEqual(sup.state, "SHUTTING_DOWN")
        self.assertEqual(old.close_calls, 1)
        self.assertFalse(old.alive)
        self.assertEqual(self.factory.created_ids(), ["model-a"])
        lease_a.release()


if __name__ == "__main__":
    unittest.main()
