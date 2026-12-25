"""Engine residency and gateway regression checks; no real weights or GPU needed."""
import contextlib
import http.client
import io
import json
import pathlib
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from idle_engine import IdleEngineLifecycle, IdleEngineError
import openai_server as api


class FakeEngine:
    modality = "text"
    caps = {}
    context_limit = 393216
    max_tokens = 393216
    vision = False

    def __init__(self):
        self.alive = True
        self.closes = 0
        self.pending = {}
        self.pending_lock = threading.Lock()

    def close(self):
        self.closes += 1
        self.alive = False


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.engine = FakeEngine()
        self.starts = 0
        self.stopping = threading.Event()
        self.busy = False
        self.manager = IdleEngineLifecycle(
            600, self.start, self.install, lambda: self.engine,
            lambda engine: self.busy, threading.Lock(), self.stopping,
            clock=lambda: self.now)

    def start(self):
        self.starts += 1
        return FakeEngine()

    def install(self, engine):
        self.engine = engine

    def watch(self):
        return self.manager.watch(lambda engine: engine.alive)

    def sleep_engine(self):
        self.now += 600
        self.assertFalse(self.watch())
        self.assertEqual("unloaded", self.manager.state)

    def test_idle_timeout_starts_after_response_finishes(self):
        old = self.engine
        with self.manager.request():
            self.now = 700
            self.assertTrue(self.watch())
            self.assertEqual(0, old.closes)
        self.now = 1299
        self.assertTrue(self.watch())
        self.now = 1300
        self.assertFalse(self.watch())
        self.assertEqual(1, old.closes)

    def test_cancelled_engine_work_delays_timeout(self):
        self.busy = True
        self.now = 900
        self.assertTrue(self.watch())
        self.busy = False
        self.now = 1499
        self.assertTrue(self.watch())
        self.now = 1500
        self.assertFalse(self.watch())

    def test_exception_releases_request_lease(self):
        with self.assertRaises(ValueError):
            with self.manager.request():
                raise ValueError("a disconnected streaming request")
        self.assertEqual(0, self.manager.users)
        self.sleep_engine()

    def test_concurrent_requests_load_only_once(self):
        self.sleep_engine()
        entered = threading.Event()
        release = threading.Event()
        original = self.manager.start

        def start():
            entered.set()
            self.assertTrue(release.wait(2))
            return original()

        self.manager.start = start
        errors = []

        def request():
            try:
                with self.manager.request():
                    self.assertTrue(self.engine.alive)
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=request) for _ in range(2)]
        threads[0].start()
        self.assertTrue(entered.wait(2))
        threads[1].start()
        release.set()
        for thread in threads:
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertEqual([], errors)
        self.assertEqual(1, self.starts)

    def test_failed_load_can_be_retried(self):
        self.sleep_engine()
        with mock.patch.object(self.manager, "start", side_effect=RuntimeError("GPU busy")):
            with self.assertRaises(IdleEngineError):
                with self.manager.request():
                    self.fail("request must not be dispatched")
        self.assertEqual("unloaded", self.manager.state)
        self.assertEqual(0, self.manager.users)
        with self.manager.request():
            self.assertTrue(self.engine.alive)

    def test_shutdown_during_load_closes_fresh_engine(self):
        self.sleep_engine()
        fresh = FakeEngine()

        def start():
            self.stopping.set()
            return fresh

        self.manager.start = start
        with self.assertRaises(IdleEngineError):
            with self.manager.request():
                self.fail("cannot install while shutting down")
        self.assertEqual(1, fresh.closes)
        self.assertIsNot(self.engine, fresh)

    def test_loaded_crash_still_reaches_crash_watchdog(self):
        self.engine.alive = False
        self.assertTrue(self.watch())

    def test_unreaped_engine_cannot_be_loaded_over(self):
        self.engine.process = mock.Mock()
        self.engine.process.poll.return_value = None
        self.now = 600
        with self.assertRaises(IdleEngineError):
            self.watch()
        self.assertEqual("unloading", self.manager.state)
        self.assertFalse(self.watch())
        with self.assertRaises(IdleEngineError):
            with self.manager.request():
                self.fail("cannot load while old process remains")
        self.assertEqual(0, self.starts)
        self.engine.process.poll.return_value = 0
        self.assertFalse(self.watch())
        with self.manager.request():
            self.assertTrue(self.engine.alive)

    def test_watchdog_does_not_restart_deliberate_sleep(self):
        self.sleep_engine()
        server = mock.Mock(engine=self.engine, idle_lifecycle=self.manager)
        start = mock.Mock()
        thread = threading.Thread(target=api.keep_engine,
                                  args=(server, start, self.stopping),
                                  kwargs={"watch": 0.005, "grace": 0})
        thread.start()
        time.sleep(0.03)
        self.stopping.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        start.assert_not_called()


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.server = api.APIServer(("127.0.0.1", 0), self.engine, "fake", api_key="secret")
        self.server.context_limit = 393216
        self.now = 0
        self.stopping = threading.Event()
        self.starts = 0

        def start():
            self.starts += 1
            return FakeEngine()

        self.manager = self.server.idle_lifecycle = IdleEngineLifecycle(
            600, start, self.server.install_idle_engine, lambda: self.server.engine,
            self.server.engine_busy, self.server.engine_swap, self.stopping,
            clock=lambda: self.now)
        self.now = 600
        self.manager.watch(api.engine_alive)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.stopping.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def request(self, path, body=None, auth=True):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        headers = {"Authorization": "Bearer secret"} if auth else {}
        if body is not None:
            headers["Content-Type"] = "application/json"
        connection.request("POST" if body is not None else "GET", path,
                           json.dumps(body) if body is not None else None, headers)
        response = connection.getresponse()
        result = response.status, json.loads(response.read())
        connection.close()
        return result

    def test_health_and_model_polling_do_not_load_engine(self):
        for _ in range(2):
            status, health = self.request("/health")
            self.assertEqual(200, status)
            self.assertFalse(health["engine_loaded"])
            self.assertEqual(200, self.request("/v1/models")[0])
        self.assertEqual(0, self.starts)

    def test_unknown_or_unauthorized_post_does_not_load(self):
        self.assertEqual(401, self.request("/v1/chat/completions", {"model": "fake"}, False)[0])
        self.assertEqual(404, self.request("/not-an-endpoint", {"model": "fake"})[0])
        self.assertEqual(0, self.starts)

    def test_unknown_path_with_idle_enabled_is_404_before_dispatch_or_load(self):
        unknown = "/v1/not-real"
        with mock.patch.object(api, "GENERATING_ENDPOINTS",
                               (*api.GENERATING_ENDPOINTS, unknown)), \
                mock.patch.object(api.APIHandler, "dispatch_post") as dispatch:
            status, body = self.request(unknown, {"model": "fake"})
        self.assertEqual(404, status)
        self.assertEqual("not_found", body["error"]["code"])
        dispatch.assert_not_called()
        self.assertEqual(0, self.starts)

    def test_post_wakes_before_dispatch_and_clears_old_prefixes(self):
        self.server.pinned_prefixes[0] = ("old engine prefix", 5)
        self.server.scheduler.slot_keys[0] = "old engine key"

        def dispatch(handler, path, body, request_id):
            self.assertTrue(handler.server.engine.alive)
            self.assertEqual(1, handler.server.idle_lifecycle.users)
            handler.send_json(200, {"reply": "hello"}, request_id)

        with mock.patch.object(api.APIHandler, "dispatch_post", dispatch):
            self.assertEqual(200, self.request("/v1/chat/completions", {"model": "fake"})[0])
        self.assertEqual(1, self.starts)
        self.assertEqual(0, self.manager.users)
        self.assertEqual({}, self.server.pinned_prefixes)
        self.assertEqual({}, self.server.scheduler.slot_keys)

    def test_pending_engine_work_is_busy_after_client_returned(self):
        self.engine.pending[1] = object()
        self.assertTrue(self.server.engine_busy(self.engine))
        self.engine.pending.clear()
        self.assertFalse(self.server.engine_busy(self.engine))


class DefaultDispatchCompatibilityTests(unittest.TestCase):
    """COLI_IDLE_TIMEOUT=0 keeps origin/dev capability-before-unknown-404 order."""

    def setUp(self):
        self.engine = FakeEngine()
        self.engine.chats = False       # decision-like engine, no generating endpoints
        self.server = api.APIServer(("127.0.0.1", 0), self.engine, "fake",
                                    api_key="secret")
        self.assertIsNone(self.server.idle_lifecycle)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def request(self, path, body=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        headers = {"Authorization": "Bearer secret"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        connection.request("POST" if body is not None else "GET", path,
                           json.dumps(body) if body is not None else None, headers)
        response = connection.getresponse()
        result = response.status, json.loads(response.read())
        connection.close()
        return result

    def test_capability_check_precedes_unknown_path_404_when_idle_disabled(self):
        unknown = "/v1/not-real"
        with mock.patch.object(api, "GENERATING_ENDPOINTS",
                               (*api.GENERATING_ENDPOINTS, unknown)):
            status, body = self.request(unknown, {"model": "fake"})
        self.assertEqual(400, status)
        self.assertEqual("unsupported_endpoint", body["error"]["code"])
        self.assertIn("does not generate text", body["error"]["message"])

    def test_ordinary_unknown_path_still_404s_when_idle_disabled(self):
        status, body = self.request("/v1/not-real", {"model": "fake"})
        self.assertEqual(404, status)
        self.assertEqual("not_found", body["error"]["code"])


class LoadDeadlineTests(unittest.TestCase):
    def test_console_free_spawn_is_explicit_windows_idle_only(self):
        group, no_window = 0x00000200, 0x08000000
        self.assertEqual(group, api.engine_spawn_flags({}, True, "win32"))
        self.assertEqual(group, api.engine_spawn_flags({"COLI_ENGINE_NO_WINDOW": "1"}, False, "win32"))
        self.assertEqual(group | no_window,
                         api.engine_spawn_flags({"COLI_ENGINE_NO_WINDOW": "1"}, True, "win32"))
        self.assertEqual(0, api.engine_spawn_flags({"COLI_ENGINE_NO_WINDOW": "1"}, True, "linux"))

    def test_timeout_and_shutdown_kill_and_reap_loading_engine(self):
        for shutdown in (False, True):
            with self.subTest(shutdown=shutdown):
                killed = threading.Event()
                stopping = threading.Event()
                if shutdown:
                    stopping.set()
                process = mock.Mock()
                process.poll.return_value = None
                process.kill.side_effect = killed.set

                def read(*args):
                    self.assertTrue(killed.wait(2))
                    raise RuntimeError("colibri engine exited unexpectedly")

                with mock.patch.object(api, "read_engine_turn", side_effect=read):
                    with self.assertRaises(api.EngineLoadError) as error:
                        api.read_engine_ready(process, lambda data: None, {}, 0.01, stopping)
                self.assertEqual("shutdown" if shutdown else "timeout", error.exception.kind)
                process.kill.assert_called_once()
                process.wait.assert_called_once_with(timeout=5)

    def test_successful_handshake_does_not_later_kill_engine(self):
        process = mock.Mock()
        process.stdout = io.BytesIO(api.READY + b"STAT 0 0 0 0\n")
        api.read_engine_ready(process, lambda data: None, {}, 1, threading.Event())
        process.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
