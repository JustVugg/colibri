"""coli cluster worker and the coordinator's registry (#3375).

(a) a coordinator that is down or refuses the token ended the worker with a raw
    traceback; the first registration now retries, then exits with one line;
(b) the worker registered before its engine listened, so a serve started meanwhile
    found a worker it could not reach; it now registers once the port accepts;
(c) the registry only hid stale nodes, never forgot them; now they are evicted and
    the node count is capped.
"""
import importlib.util
import socket
import sys
import types
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import cluster  # noqa: E402
from cluster import ClusterRegistry  # noqa: E402

loader = SourceFileLoader("coli_cluster_worker_3375", str(HERE / "coli"))
spec = importlib.util.spec_from_loader(loader.name, loader)
coli = importlib.util.module_from_spec(spec)
loader.exec_module(coli)


def node(i):
    return {"node_id": f"n{i}", "host": "10.0.0.2", "port": 9100 + i, "role": "expert"}


class RegistryBounds(unittest.TestCase):
    def test_stale_nodes_are_forgotten_not_only_hidden(self):
        clock = [1000.0]
        with mock.patch.object(cluster.time, "monotonic", lambda: clock[0]):
            registry = ClusterRegistry(stale_after=1.0)
            for i in range(3):
                registry.register(node(i))
            clock[0] += 5                       # stale: hidden, still remembered
            self.assertEqual(registry.snapshot()["nodes"], [])
            self.assertEqual(len(registry._nodes), 3)
            clock[0] += 6                       # past 10 x stale_after: forgotten
            self.assertEqual(registry.snapshot()["nodes"], [])
            self.assertEqual(len(registry._nodes), 0)
            self.assertEqual(len(registry._last_seen), 0)
            with self.assertRaises(KeyError):   # the worker's heartbeat re-registers
                registry.heartbeat("n0")

    def test_registry_is_capped_but_known_nodes_still_register(self):
        registry = ClusterRegistry()
        with mock.patch.object(cluster, "MAX_NODES", 2):
            registry.register(node(0))
            registry.register(node(1))
            with self.assertRaises(ValueError):
                registry.register(node(2))
            registry.register(node(1))          # a known node re-registers
        self.assertEqual(len(registry._nodes), 2)


class Engine:
    """A worker engine that listens at once and exits 7."""
    killed = False

    def __init__(self, *_a, **_kw):
        Engine.killed = False

    def __enter__(self): return self
    def __exit__(self, *_exc): return False
    def wait(self): return 7
    def poll(self): return None
    def kill(self): Engine.killed = True


class WorkerRegistration(unittest.TestCase):
    def run_worker(self, register, listening=True):
        events = []

        def wait(p, host, port):
            events.append(("listen", host, port))
            p.returncode = 3
            return listening

        def fake_register(coordinator, record):
            events.append(("register", record["node_id"]))
            return register(coordinator, record)

        a = types.SimpleNamespace(model="/m", cap=24, ebits=8, dbits=8, port=9100,
                                  layers="all", coordinator="http://10.0.0.1:8765",
                                  advertise_host="10.0.0.2", node_id="mac-a")
        family = types.SimpleNamespace(descriptor=types.SimpleNamespace(id="glm"))
        with mock.patch.object(coli, "need_worker_model", return_value="/tmp/engine"), \
             mock.patch.object(coli, "resolve_model", return_value=family), \
             mock.patch.object(coli, "env_for", return_value={}), \
             mock.patch.object(coli.subprocess, "Popen", Engine), \
             mock.patch.object(coli, "wait_for_listen", wait), \
             mock.patch.object(cluster, "register", fake_register), \
             mock.patch.object(cluster, "heartbeat", lambda *_a: None), \
             mock.patch.object(coli.time, "sleep") as sleep, \
             mock.patch("builtins.print"):
            code = coli.cmd_cluster_worker(a)
        return code, events, sleep

    def test_registers_after_the_engine_listens_and_keeps_its_exit_code(self):
        code, events, _ = self.run_worker(lambda *_a: {})
        self.assertEqual(events, [("listen", "127.0.0.1", 9100), ("register", "mac-a")])
        self.assertEqual(code, 7)

    def test_engine_that_exits_while_loading_is_never_registered(self):
        code, events, _ = self.run_worker(lambda *_a: {}, listening=False)
        self.assertEqual(events, [("listen", "127.0.0.1", 9100)])
        self.assertEqual(code, 3)

    def test_first_registration_retries_while_the_coordinator_starts(self):
        answers = iter([OSError("refused"), OSError("refused"), {}])

        def register(*_a):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer
        code, events, sleep = self.run_worker(register)
        self.assertEqual(code, 7)
        self.assertEqual([e[0] for e in events].count("register"), 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list][:2], [1, 2])

    def test_unreachable_coordinator_is_one_line_and_stops_the_engine(self):
        def down(*_a):
            raise OSError("[Errno 111] Connection refused")
        with self.assertRaises(SystemExit) as stop:
            self.run_worker(down)
        self.assertIsInstance(stop.exception.code, str)
        self.assertIn("http://10.0.0.1:8765", stop.exception.code)
        self.assertIn("COLI_CLUSTER_TOKEN", stop.exception.code)
        self.assertTrue(Engine.killed)


    def test_refused_token_is_not_retried(self):
        import urllib.error
        def refused(*_a):
            raise urllib.error.HTTPError("http://10.0.0.1:8765/register", 401, "Unauthorized", {}, None)
        with mock.patch.object(coli.time, "sleep") as sleep, self.assertRaises(SystemExit) as stop:
            coli.cluster_register_first("http://10.0.0.1:8765", node(0), refused)
        self.assertIn("COLI_CLUSTER_TOKEN", stop.exception.code)
        sleep.assert_not_called()


class WaitForListen(unittest.TestCase):
    def test_true_once_the_port_accepts(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0)); listener.listen(1)
            port = listener.getsockname()[1]
            alive = types.SimpleNamespace(poll=lambda: None)
            self.assertTrue(coli.wait_for_listen(alive, "127.0.0.1", port))

    def test_false_when_the_process_exits_first(self):
        exited = types.SimpleNamespace(poll=lambda: 1)
        self.assertFalse(coli.wait_for_listen(exited, "127.0.0.1", 9))


if __name__ == "__main__":
    unittest.main()
